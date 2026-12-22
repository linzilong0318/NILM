#ifndef NILM_LGBM_DATA_H
#define NILM_LGBM_DATA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NILM_LGBM_NUM_CLASS   18
#define NILM_LGBM_NUM_TREES   5400
#define NILM_LGBM_NUM_ITER    300
#define NILM_NUM_LABELS       18

extern const uint8_t  nilm_lgbm_feat[];
extern const float    nilm_lgbm_thr[];
extern const int8_t   nilm_lgbm_left[];
extern const int8_t   nilm_lgbm_right[];
extern const int16_t  nilm_lgbm_leaf[];
extern const float    nilm_lgbm_leaf_scale[];
extern const uint16_t nilm_lgbm_tree_in_off[];
extern const uint16_t nilm_lgbm_tree_leaf_off[];
extern const char *const nilm_label_names[];

#ifdef __cplusplus
}
#endif

#endif /* NILM_LGBM_DATA_H */
