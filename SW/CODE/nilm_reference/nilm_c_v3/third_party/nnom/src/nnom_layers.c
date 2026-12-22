/*
 * Copyright (c) 2018-2020
 * Jianjia Ma
 * majianjia@live.com
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Change Logs:
 * Date           Author       Notes
 * 2019-02-05     Jianjia Ma   The first version
 */

#include <stdint.h>
#include <string.h>
#include <stdbool.h>

#include "nnom.h"
#include "nnom_local.h"
#include "nnom_layers.h"

nnom_3d_shape_t shape(size_t h, size_t w, size_t c)
{
	nnom_3d_shape_t s;
	s.h = h;
	s.w = w;
	s.c = c;
	return s;
}
nnom_3d_shape_t kernel(size_t h, size_t w)
{
	return shape(h, w, 1);
}
nnom_3d_shape_t stride(size_t h, size_t w)
{
	return shape(h, w, 1);
}
nnom_3d_shape_t dilation(size_t h, size_t w)
{
	return shape(h, w, 1);
}

// this function has to be used while assign a io for a layer.
// because the io needs to know who is its owner.
nnom_layer_io_t *io_init(void *owner_layer, nnom_layer_io_t *io)
{
	io->owner = (nnom_layer_t *)owner_layer;
	return io;
}

// this function is to add a new IO to current inited IO
// input, the targeted IO that the new IO will be added to
// output , the new IO
