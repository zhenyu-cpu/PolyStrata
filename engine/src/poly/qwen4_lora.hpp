// src/poly/qwen4_lora.hpp - Runtime loader for Hugging Face PEFT LoRA adapters on Qwen4's attention projections.
//
// The adapter is the ordinary PEFT layout (`adapter_config.json` + `adapter_model.safetensors`), the same files
// vLLM serves with `--enable-lora`.  Qwen4's full-attention layers keep `q_proj`, `k_proj`, `v_proj` and `o_proj`
// as four plain matrices, so a low-rank branch `y += scale * B (A x)` runs beside the quantized base product:
// the base weights are never rewritten and the delta stays in F32, so nothing is quantized a second time.
//
// Only what such an adapter can target is accepted: rank/alpha from the config, ten projections (full attention's
// q/k/v/o, the Gated Delta Net's in_proj_qkv/in_proj_z/out_proj, the shared expert's gate/up/down), F32 or BF16
// payloads, no DoRA / rsLoRA / fan-in-fan-out.  A shape that disagrees with the model fails at load.
#pragma once

#include "qwen4_loop.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace strata::poly {

/// One low-rank pair: A is [rank, n_in] row-major, B is [n_out, rank] row-major (PEFT's own layout).
struct Qwen4LoraMatrix {
    std::vector<float> a;
    std::vector<float> b;
    int n_in = 0, n_out = 0;
    bool ok() const { return n_in > 0 && n_out > 0 && !a.empty() && !b.empty(); }
};

struct Qwen4LoraLayer {
    Qwen4LoraMatrix q, k, v, o;   ///< self_attn's four projections
    Qwen4LoraMatrix gdno;         ///< linear_attn.out_proj (Gated Delta Net's output projection)
    Qwen4LoraMatrix shd;          ///< mlp.shared_expert.down_proj
    Qwen4LoraMatrix gdnqkv;         ///< linear_attn.in_proj_qkv (the fused attn_qkv_gate's first conv_dim rows)
    Qwen4LoraMatrix gdnz;           ///< linear_attn.in_proj_z (the fused attn_qkv_gate's remaining d_inner rows)
    Qwen4LoraMatrix shgate, shup;   ///< mlp.shared_expert.gate_proj / up_proj, either side of the shared swiglu
};

/// The modules an adapter may target, in the order of Qwen4LoraLayer's fields.  Anything else is refused: a
/// partial application is a different model.
inline const char* const* qwen4_lora_modules() {
    static const char* const kModules[] = {".self_attn.q_proj",  ".self_attn.k_proj", ".self_attn.v_proj",
                                           ".self_attn.o_proj",  ".linear_attn.out_proj",
                                           ".mlp.shared_expert.down_proj", ".linear_attn.in_proj_qkv",
                                           ".linear_attn.in_proj_z", ".mlp.shared_expert.gate_proj",
                                           ".mlp.shared_expert.up_proj"};
    return kModules;
}
inline constexpr int kQwen4LoraModules = 10;

struct Qwen4Lora {
    std::string path;
    int rank = 0;
    float scale = 1.0f;   ///< lora_alpha / r, PEFT's default scaling (no rsLoRA)
    std::map<int, Qwen4LoraLayer> layers;   ///< GGUF block index -> the projections that layer has
};

namespace qwen4_lora_detail {

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t) v << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

}  // namespace qwen4_lora_detail

/// Reads a PEFT adapter from a directory (`adapter_config.json` + `adapter_model.safetensors`) or from the
/// `.safetensors` itself, whose config sits beside it.  Throws on anything the engine cannot apply.
inline Qwen4Lora load_qwen4_lora(const std::string& raw) {
    namespace fs = std::filesystem;
    using namespace qwen4_lora_detail;

    Qwen4Lora out;
    out.path = raw;
    fs::path cfg_path, w_path;
    const fs::path p(raw);
    if (fs::is_directory(p)) {
        cfg_path = p / "adapter_config.json";
        w_path = p / "adapter_model.safetensors";
    } else if (fs::is_regular_file(p)) {
        if (p.extension() == ".json") {
            cfg_path = p;
            w_path = p;
            w_path.replace_filename("adapter_model.safetensors");
        } else {
            w_path = p;
            cfg_path = p;
            cfg_path.replace_filename("adapter_config.json");
        }
    } else {
        throw std::runtime_error("--lora path does not exist: " + raw);
    }
    if (!fs::is_regular_file(cfg_path))
        throw std::runtime_error("--lora: missing adapter_config.json (" + cfg_path.string() + ")");
    if (!fs::is_regular_file(w_path))
        throw std::runtime_error("--lora: missing adapter_model.safetensors (" + w_path.string() + ")");

    // ---- adapter_config.json ----
    const qwen4_loop_detail::JsonVal cfg = qwen4_loop_detail::JsonParser(qwen4_loop_detail::read_text_file(cfg_path)).parse();
    if (cfg.kind != qwen4_loop_detail::JsonVal::kObj) throw std::runtime_error("--lora: adapter_config.json is not an object");
    auto num = [&](const char* k, double dflt) {
        const auto* v = cfg.get(k);
        return v && v->kind == qwen4_loop_detail::JsonVal::kNum ? v->num : dflt;
    };
    auto flag = [&](const char* k) {
        const auto* v = cfg.get(k);
        return v && v->kind == qwen4_loop_detail::JsonVal::kBool && v->b;
    };
    if (const auto* peft = cfg.get("peft_type"); peft && peft->kind == qwen4_loop_detail::JsonVal::kStr && peft->str != "LORA")
        throw std::runtime_error("--lora: peft_type is '" + peft->str + "', not LORA");
    if (flag("use_dora")) throw std::runtime_error("--lora: DoRA adapters are not supported");
    if (flag("use_rslora")) throw std::runtime_error("--lora: rsLoRA adapters are not supported");
    if (flag("fan_in_fan_out")) throw std::runtime_error("--lora: fan_in_fan_out adapters are not supported");
    out.rank = (int) num("r", 0);
    const double alpha = num("lora_alpha", (double) out.rank);
    if (out.rank <= 0 || out.rank > 1024) throw std::runtime_error("--lora: bad rank r=" + std::to_string(out.rank));
    out.scale = (float) (alpha / (double) out.rank);

    // ---- adapter_model.safetensors ----
    std::ifstream sf(w_path, std::ios::binary);
    if (!sf) throw std::runtime_error("--lora: cannot open " + w_path.string());
    sf.seekg(0, std::ios::end);
    const std::streampos end_pos = sf.tellg();
    if (!sf || end_pos < 0) throw std::runtime_error("--lora: cannot size " + w_path.string());
    const uint64_t file_size = (uint64_t) end_pos;
    sf.seekg(0, std::ios::beg);
    if (file_size < 8) throw std::runtime_error("--lora: safetensors file is truncated");
    uint64_t header_len = 0;
    sf.read(reinterpret_cast<char*>(&header_len), 8);
    if (!sf || header_len == 0 || header_len > (64ull << 20) || header_len > file_size - 8)
        throw std::runtime_error("--lora: invalid safetensors header length");
    std::string hdr_str((size_t) header_len, '\0');
    sf.read(hdr_str.data(), (std::streamsize) header_len);
    if (!sf) throw std::runtime_error("--lora: failed reading the safetensors header");
    const uint64_t data_base = 8 + header_len;
    const uint64_t payload = file_size - data_base;
    const auto hdr = qwen4_loop_detail::JsonParser(hdr_str).parse();
    if (hdr.kind != qwen4_loop_detail::JsonVal::kObj) throw std::runtime_error("--lora: safetensors header is not an object");

    std::map<std::string, qwen4_loop_detail::StEntry> entries;
    for (const auto& [name, val] : hdr.obj) {
        if (name == "__metadata__" || val.kind != qwen4_loop_detail::JsonVal::kObj) continue;
        qwen4_loop_detail::StEntry e;
        const auto* dt = val.get("dtype");
        const auto* sh = val.get("shape");
        const auto* offs = val.get("data_offsets");
        if (!dt || dt->kind != qwen4_loop_detail::JsonVal::kStr || !sh ||
            sh->kind != qwen4_loop_detail::JsonVal::kArr || !offs ||
            offs->kind != qwen4_loop_detail::JsonVal::kArr || offs->arr.size() != 2)
            throw std::runtime_error("--lora: malformed safetensors entry: " + name);
        e.dtype = dt->str;
        for (const auto& d : sh->arr) {
            if (d.kind != qwen4_loop_detail::JsonVal::kNum || d.num <= 0 || d.num > 1e15 || std::floor(d.num) != d.num)
                throw std::runtime_error("--lora: bad shape for " + name);
            e.shape.push_back((int64_t) d.num);
        }
        e.off0 = (uint64_t) offs->arr[0].num;
        e.off1 = (uint64_t) offs->arr[1].num;
        if (e.off1 < e.off0 || e.off1 > payload) throw std::runtime_error("--lora: out-of-bounds offsets for " + name);
        entries[name] = std::move(e);
    }

    // Reads a tensor as F32, [rows, cols] row-major.
    auto read_f32 = [&](const std::string& key, int64_t rows, int64_t cols) -> std::vector<float> {
        const auto it = entries.find(key);
        if (it == entries.end()) throw std::runtime_error("--lora: missing tensor " + key);
        const auto& e = it->second;
        if (e.shape.size() != 2 || e.shape[0] != rows || e.shape[1] != cols)
            throw std::runtime_error("--lora: tensor " + key + " is not [" + std::to_string(rows) + ", " +
                                     std::to_string(cols) + "]");
        const size_t n = (size_t) rows * (size_t) cols;
        const size_t bytes = e.off1 - e.off0;
        std::vector<float> v(n);
        if (e.dtype == "F32") {
            if (bytes != n * 4) throw std::runtime_error("--lora: bad F32 size for " + key);
            sf.seekg((std::streamoff) (data_base + e.off0), std::ios::beg);
            sf.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (n * 4));
            if (!sf) throw std::runtime_error("--lora: failed reading " + key);
        } else if (e.dtype == "BF16") {
            if (bytes != n * 2) throw std::runtime_error("--lora: bad BF16 size for " + key);
            std::vector<uint16_t> raw(n);
            sf.seekg((std::streamoff) (data_base + e.off0), std::ios::beg);
            sf.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) (n * 2));
            if (!sf) throw std::runtime_error("--lora: failed reading " + key);
            for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f32(raw[i]);
        } else {
            throw std::runtime_error("--lora: tensor " + key + " is " + e.dtype + "; F32 or BF16 only");
        }
        return v;
    };

    // Every low-rank tensor must be one this engine applies.  An adapter that also changes modules it cannot run
    // (a Gated Delta Net out_proj, the shared expert, the fused routed experts) would be applied in part only,
    // which is a different model: refuse it instead of loading a fragment.
    std::map<std::string, int> unsupported;
    for (const auto& [name, entry] : entries) {
        (void) entry;
        const size_t at = name.find(".lora_");
        if (at == std::string::npos) continue;
        const std::string module = name.substr(0, at);
        bool ok = false;
        for (int i = 0; i < kQwen4LoraModules; ++i) {
            const char* proj = qwen4_lora_modules()[i];
            const size_t n = std::strlen(proj);
            if (module.size() >= n && module.compare(module.size() - n, n, proj) == 0) {
                ok = true;
                break;
            }
        }
        if (ok) continue;
        std::string kind = module;   // "...layers.12.mlp.shared_expert.down_proj" -> "mlp.shared_expert.down_proj"
        const size_t lay = kind.find(".layers.");
        if (lay != std::string::npos) {
            const size_t dot = kind.find('.', lay + std::strlen(".layers."));
            if (dot != std::string::npos) kind = kind.substr(dot + 1);
        }
        ++unsupported[kind];
    }
    if (!unsupported.empty()) {
        std::string what;
        for (const auto& [kind, n] : unsupported) {
            if (!what.empty()) what += ", ";
            what += kind + " (" + std::to_string(std::max(1, n / 2)) + " layers)";
        }
        throw std::runtime_error("--lora: the adapter also changes " + what +
                                 ", which this engine cannot apply; applying only part of the edit would be a "
                                 "different model, so it is refused");
    }

    // base_model.model.model.language_model.layers.<N><module>.lora_A[.default].weight
    std::map<std::pair<int, int>, std::array<std::string, 2>> pairs;   // (layer, module) -> {A, B}
    for (const auto& [name, entry] : entries) {
        (void) entry;
        const bool is_a = ends_with(name, ".lora_A.weight") || ends_with(name, ".lora_A.default.weight");
        const bool is_b = ends_with(name, ".lora_B.weight") || ends_with(name, ".lora_B.default.weight");
        if (!is_a && !is_b) continue;
        const size_t at = name.find(".layers.");
        if (at == std::string::npos) continue;
        const size_t n0 = at + std::strlen(".layers.");
        size_t n1 = n0;
        while (n1 < name.size() && std::isdigit((unsigned char) name[n1])) ++n1;
        if (n1 == n0) continue;
        int which = -1;
        for (int i = 0; i < kQwen4LoraModules; ++i) {
            const char* proj = qwen4_lora_modules()[i];
            const size_t n = std::strlen(proj);
            if (name.size() > n1 + n && name.compare(n1, n, proj) == 0) {
                which = i;
                break;
            }
        }
        if (which < 0) continue;
        pairs[{std::stoi(name.substr(n0, n1 - n0)), which}][is_a ? 0 : 1] = name;
    }
    for (const auto& [key, names] : pairs) {
        const auto& [il, which] = key;
        if (names[0].empty() || names[1].empty())
            throw std::runtime_error("--lora: layer " + std::to_string(il) + " " + names[0] + names[1] +
                                     " has only one half of its low-rank pair");
        const auto& ea = entries.at(names[0]);
        const auto& eb = entries.at(names[1]);
        if (ea.shape.size() != 2 || eb.shape.size() != 2 || ea.shape[0] != out.rank || eb.shape[1] != out.rank)
            throw std::runtime_error("--lora: layer " + std::to_string(il) + " is not rank " + std::to_string(out.rank));
        Qwen4LoraMatrix m;
        m.n_in = (int) ea.shape[1];
        m.n_out = (int) eb.shape[0];
        m.a = read_f32(names[0], out.rank, m.n_in);
        m.b = read_f32(names[1], m.n_out, out.rank);
        Qwen4LoraLayer& L = out.layers[il];
        Qwen4LoraMatrix* slot = which == 0 ? &L.q
                               : which == 1 ? &L.k
                               : which == 2 ? &L.v
                               : which == 3 ? &L.o
                               : which == 4 ? &L.gdno
                               : which == 5 ? &L.shd
                               : which == 6 ? &L.gdnqkv
                               : which == 7 ? &L.gdnz
                               : which == 8 ? &L.shgate
                                            : &L.shup;
        *slot = std::move(m);
    }
    if (out.layers.empty())
        throw std::runtime_error("--lora: no supported LoRA pairs found in " + w_path.string());
    return out;
}

}  // namespace strata::poly
