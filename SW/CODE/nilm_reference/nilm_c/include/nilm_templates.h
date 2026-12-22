#ifndef NILM_TEMPLATES_H
#define NILM_TEMPLATES_H

/* 自动生成: tools/gen_templates.py, 勿手工修改 */
#define NILM_NUM_LABELS 34

#ifdef __cplusplus
extern "C" {
#endif

extern const int nilm_num_labels;
extern const char *const nilm_label_names[NILM_NUM_LABELS];
extern const int nilm_tpl_count[NILM_NUM_LABELS];
extern const float *const nilm_tpl_data[NILM_NUM_LABELS];   /* [count][4] */
extern const float *const nilm_scale_data[NILM_NUM_LABELS]; /* [4] */

#ifdef __cplusplus
}
#endif

#endif /* NILM_TEMPLATES_H */
