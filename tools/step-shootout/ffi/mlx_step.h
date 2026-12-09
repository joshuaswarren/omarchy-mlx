/* step-shootout C ABI over libmlx.so imported functions. */
#ifndef MLX_STEP_H
#define MLX_STEP_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlx_step mlx_step_t;

/* Import a .mlxfn step graph. Returns NULL on error (see mlx_step_err). */
mlx_step_t* mlx_step_open(const char* mlxfn_path);

/* One decode step: greedy next token from the imported graph's logits.
 * token_id = previous sampled token, pos = sequence position.
 * Writes the next token id to *next_id. Returns 0 on success. */
int mlx_step_token(mlx_step_t* s, int32_t token_id, int64_t pos,
                   int32_t* next_id);

void mlx_step_close(mlx_step_t* s);
const char* mlx_step_err(void);

#ifdef __cplusplus
}
#endif
#endif
