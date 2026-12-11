#include <iostream>

#include "myproject.h"
#include "parameters.h"


void myproject(
    input_t input_1[32],
    result_t layer6_out[6]
) {

    // hls-fpga-machine-learning insert IO
    #pragma HLS ARRAY_RESHAPE variable=input_1 complete dim=0
    #pragma HLS ARRAY_PARTITION variable=layer6_out complete dim=0
    #pragma HLS INTERFACE ap_vld port=input_1,layer6_out 
    #pragma HLS DATAFLOW

    // hls-fpga-machine-learning insert load weights
#ifndef __SYNTHESIS__
    static bool loaded_weights = false;
    if (!loaded_weights) {
        nnet::load_weights_from_txt<_0_weight_t, 2048>(w2, "w2.txt");
        nnet::load_weights_from_txt<_0_bias_t, 64>(b2, "b2.txt");
        nnet::load_weights_from_txt<_2_weight_t, 2048>(w4, "w4.txt");
        nnet::load_weights_from_txt<_2_bias_t, 32>(b4, "b4.txt");
        nnet::load_weights_from_txt<_4_weight_t, 192>(w6, "w6.txt");
        nnet::load_weights_from_txt<_4_bias_t, 6>(b6, "b6.txt");
        loaded_weights = true;    }
#endif
    // ****************************************
    // NETWORK INSTANTIATION
    // ****************************************

    // hls-fpga-machine-learning insert layers

    _0_result_t layer2_out[64];
    #pragma HLS ARRAY_PARTITION variable=layer2_out complete dim=0

    layer3_t layer3_out[64];
    #pragma HLS ARRAY_PARTITION variable=layer3_out complete dim=0

    _2_result_t layer4_out[32];
    #pragma HLS ARRAY_PARTITION variable=layer4_out complete dim=0

    layer5_t layer5_out[32];
    #pragma HLS ARRAY_PARTITION variable=layer5_out complete dim=0

    nnet::dense<input_t, _0_result_t, config2>(input_1, layer2_out, w2, b2); // _0

    nnet::relu<_0_result_t, layer3_t, relu_config3>(layer2_out, layer3_out); // _1

    nnet::dense<layer3_t, _2_result_t, config4>(layer3_out, layer4_out, w4, b4); // _2

    nnet::relu<_2_result_t, layer5_t, relu_config5>(layer4_out, layer5_out); // _3

    nnet::dense<layer5_t, result_t, config6>(layer5_out, layer6_out, w6, b6); // _4

}

