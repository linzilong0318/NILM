
/*
 * Copyright (c) 2018-2020
 * Jianjia Ma
 * majianjia@live.com
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * ------------------------------------------------------------------
 * 【裁剪版】全局池化层：仅保留 GlobalAvgPool（CNN1D 使用）。
 * 原始版本的 GlobalMaxPool / GlobalSumPool / *_s() 构造函数已删除；
 * avgpool_run 只保留 int8/HWC 路径（per-tensor 量化模型使用）。
 * ------------------------------------------------------------------
 */

#include <stdint.h>
#include <string.h>
#include <stdbool.h>

#include "nnom.h"
#include "nnom_local.h"
#include "nnom_layers.h"
#include "layers/nnom_global_pool.h"

nnom_layer_t *global_avgpool_s(const nnom_global_pool_config_t *config)
{
	nnom_maxpool_layer_t * cl = (nnom_maxpool_layer_t *)GlobalAvgPool();
	if(cl)
	{
		cl->super.config = (void*) config;
		cl->output_shift = config->output_shift;
	}
	return (nnom_layer_t *)cl;
}

nnom_layer_t *GlobalAvgPool(void)
{
	// 先创建普通池化层，kernel/stride 由 global_pool_build() 补全
	nnom_layer_t *layer = MaxPool(kernel(0, 0), stride(0, 0), PADDING_VALID);

	if (layer != NULL)
	{
		layer->type = NNOM_GLOBAL_AVGPOOL;
		layer->run = avgpool_run; // 全局池化与普通平均池化共用 runner
		layer->build = global_pool_build;
	}

	return (nnom_layer_t *)layer;
}

nnom_status_t global_pool_build(nnom_layer_t *layer)
{
	nnom_maxpool_layer_t *cl = (nnom_maxpool_layer_t *)layer;

	// get the tensor from last layer's output
	layer->in->tensor = layer->in->hook.io->tensor;

	// create new tensor for output
	layer->out->tensor = new_tensor(NNOM_QTYPE_PER_TENSOR, 1, tensor_get_num_channel(layer->in->tensor));

	nnom_shape_data_t dim[1] = {tensor_get_num_channel(layer->in->tensor)}; // fill the first 2 dim later
	tensor_set_attr_v(layer->out->tensor, layer->in->tensor->q_dec[0], 0, dim, sizeof(dim)/sizeof(nnom_shape_data_t), 8); 
	
	// see if the activation will change the q format
	if(layer->actail) 
		layer->out->tensor->q_dec[0] = act_get_dec_bit(layer->actail->type, layer->out->tensor->q_dec[0]);

	// 全局池化使用普通池化的 *_run()，因此在这里补全 kernel/stride/padding
	cl->kernel = shape(layer->in->tensor->dim[0], layer->in->tensor->dim[1], 1);
	cl->stride = shape(1, 1, 1);
	cl->pad = shape(0, 0, 0);
	cl->padding_type = PADDING_VALID;

	// avg pooling 需要计算缓冲: 2*dim_im_out*ch_im_in
	layer->comp->size = 2 * layer->out->tensor->dim[0] * layer->in->tensor->dim[2];

	return NN_SUCCESS;
}

/*
 * 平均池化 runner（裁剪：仅 int8 / HWC / 支持全局池化）。
 * 原本位于 nnom_avgpool.c，仅被 GlobalAvgPool 使用，故合并到此。
 */
nnom_status_t avgpool_run(nnom_layer_t *layer)
{
	nnom_maxpool_layer_t *cl = (nnom_maxpool_layer_t *)(layer);
	uint16_t out_x, out_y;

	// 全局池化：输出只有 1 个点
	if (layer->out->tensor->num_dim == 1)
	{
		out_x = 1;
		out_y = 1;
	}
	else // 普通池化
	{
		out_x = layer->out->tensor->dim[1]; // W
		out_y = layer->out->tensor->dim[0]; // H
	}

	local_avepool_q7_HWC(layer->in->tensor->p_data,
			layer->in->tensor->dim[1], layer->in->tensor->dim[0], layer->in->tensor->dim[2],
			cl->kernel.w, cl->kernel.h,
			cl->pad.w, cl->pad.h,
			cl->stride.w, cl->stride.h,
			out_x, out_y,
			cl->output_shift,
			NULL,
			layer->out->tensor->p_data);

	return NN_SUCCESS;
}
