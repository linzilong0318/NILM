/*
 * Copyright (c) 2018-2020
 * Jianjia Ma
 * majianjia@live.com
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * ------------------------------------------------------------------
 * 【裁剪版】仅保留 CNN1D 部署所需的层：
 *   input / output / conv2d(含 1D) / activation(ReLU) /
 *   maxpool / global_pool / dense / softmax / baselayer
 * 其余层（concat/cropping/dw_conv/flatten/reshape/lambda/
 * matrix/rnn/avgpool/sumpool/upsample/zero_padding 等）已删除。
 * ------------------------------------------------------------------
 */

#ifndef __NNOM_LAYERS_H__
#define __NNOM_LAYERS_H__

#ifdef __cplusplus
extern "C" {
#endif


#include <stdint.h>
#include <string.h>
#include <stdbool.h>

#include "nnom.h"

// properties
nnom_3d_shape_t shape(size_t h, size_t w, size_t c);
nnom_3d_shape_t kernel(size_t h, size_t w);
nnom_3d_shape_t stride(size_t h, size_t w);
nnom_3d_shape_t dilation(size_t h, size_t w);
nnom_border_t border(size_t top, size_t bottom, size_t left, size_t right);
size_t shape_size(nnom_3d_shape_t* s);

// this function is to add a new IO to current inited IO
// input, the targeted IO that the new IO will be added to
// output , the new IO
nnom_layer_io_t* io_add_aux(nnom_layer_io_t* targeted_io);
nnom_layer_io_t *io_init(void *owner_layer, nnom_layer_io_t *io);

#define NN_CEILIF(x,y) ((x+y-1)/y)

#include "layers/nnom_activation.h"
#include "layers/nnom_conv2d.h"
#include "layers/nnom_dense.h"
#include "layers/nnom_global_pool.h"
#include "layers/nnom_input.h"
#include "layers/nnom_maxpool.h"
#include "layers/nnom_output.h"
#include "layers/nnom_softmax.h"

// Layer APIs ******

// input/output
nnom_layer_t *Input(nnom_3d_shape_t input_shape, void *p_buf);
nnom_layer_t *Output(nnom_3d_shape_t output_shape, void *p_buf);

// Pooling
nnom_layer_t *MaxPool(nnom_3d_shape_t k, nnom_3d_shape_t s, nnom_padding_t pad);
nnom_layer_t *GlobalAvgPool(void);

// Activation
nnom_layer_t *Activation(nnom_activation_t *act);
nnom_layer_t *ReLU(void);
nnom_layer_t *Softmax(void);

// conv2d
nnom_layer_t *Conv2D(uint32_t filters, nnom_3d_shape_t k, nnom_3d_shape_t s, nnom_3d_shape_t d, nnom_padding_t pad,
					 const nnom_weight_t *w, const nnom_bias_t *b);

// fully connected, dense
nnom_layer_t *Dense(size_t output_unit, const nnom_weight_t *w, const nnom_bias_t *b);

// building methods
nnom_status_t default_build(nnom_layer_t* layer);
nnom_status_t input_build(nnom_layer_t* layer);

nnom_status_t conv2d_build(nnom_layer_t* layer);
nnom_status_t dense_build(nnom_layer_t* layer);

nnom_status_t maxpool_build(nnom_layer_t* layer);
nnom_status_t global_pool_build(nnom_layer_t* layer);

// run
nnom_status_t input_run(nnom_layer_t* layer);
nnom_status_t output_run(nnom_layer_t* layer);
nnom_status_t default_run(nnom_layer_t* layer);  // simply copy data from input to output

nnom_status_t conv2d_run(nnom_layer_t* layer);
nnom_status_t dense_run(nnom_layer_t* layer);

nnom_status_t activation_run(nnom_layer_t* layer);
nnom_status_t softmax_run(nnom_layer_t* layer);

nnom_status_t maxpool_run(nnom_layer_t* layer);

// Activation APIs
nnom_activation_t* act_relu(void);
nnom_status_t act_tensor_run(nnom_activation_t* act, nnom_tensor_t* tensor);
int32_t act_get_dec_bit(nnom_activation_type_t type, int32_t dec_bit);

#ifdef __cplusplus
}
#endif

#endif /* __NNOM_LAYERS_H__ */
