#ifndef DORY2_LORA_H
#define DORY2_LORA_H

#include "dory2_common.h"
#include "dory2_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Exact runtime LoRA adapter loader (zero base-weight mutation)
 * Loads PEFT safetensors directory (adapter_model.safetensors +
 * adapter_config.json) or single .safetensors / .gguf LoRA file.
 * Applies y = base(x) + scale * ((x @ A^T) @ B^T) directly in Metal 4
 * without mutating or re-quantizing base weights.
 * -------------------------------------------------------------------------- */

#define DORY2_LORA_MAX_MODULES 512u

typedef struct dory2_lora_entry {
    char          target_name[128]; /* canonical HF weight name, e.g. model.layers.5.mixer.q_proj.weight */
    uint32_t      rank;
    uint32_t      in_dim;
    uint32_t      out_dim;
    float         scale;            /* (alpha / rank) * global_scale */
    dory2_dtype_t dtype_a;          /* F32, F16, or BF16 */
    dory2_dtype_t dtype_b;
    const void   *data_a;           /* [rank, in_dim] row-major */
    const void   *data_b;           /* [out_dim, rank] row-major */
    size_t        bytes_a;
    size_t        bytes_b;
} dory2_lora_entry_t;

typedef struct dory2_lora_adapter dory2_lora_adapter_t;

dory2_status_t dory2_lora_open(dory2_lora_adapter_t **out, const char *path, float global_scale);
void           dory2_lora_close(dory2_lora_adapter_t *la);
uint32_t       dory2_lora_count(const dory2_lora_adapter_t *la);
const dory2_lora_entry_t *dory2_lora_at(const dory2_lora_adapter_t *la, uint32_t idx);
const dory2_lora_entry_t *dory2_lora_find(const dory2_lora_adapter_t *la, const char *target_weight_name);
uint32_t       dory2_lora_max_rank(const dory2_lora_adapter_t *la);

/* Offline NoPE rotation compatibility metadata & fail-closed startup guard */
bool           dory2_lora_is_nope_rotated(const dory2_lora_adapter_t *la);
const char    *dory2_lora_nope_rotations_sha256(const dory2_lora_adapter_t *la);
const char    *dory2_lora_base_weights_sha256(const dory2_lora_adapter_t *la);
bool           dory2_lora_has_nope_attn_modules(
    const dory2_lora_adapter_t *la,
    const dory2_geom_t         *geom,
    char                       *first_hit,
    size_t                      first_hit_cap);
dory2_status_t dory2_lora_validate_offline_nope(
    const dory2_lora_adapter_t *la,
    const dory2_geom_t         *geom,
    bool                        kv_rot_offline,
    char                       *err_buf,
    size_t                      err_cap);

/* Multi-adapter CLI spec parser: "<name>=<path>" or bare "<path>" (registers as "default") */
bool           dory2_lora_valid_name(const char *name);
dory2_status_t dory2_lora_parse_spec(
    const char *spec,
    char       *out_name,
    size_t      name_cap,
    char       *out_path,
    size_t      path_cap);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_LORA_H */
