/*
pkg here like .h in C
constants, functions, types that can be accessed later by any module

import params.svh from runs -- svh - systemverilog header
makes it easy to have variable widths for the w,w,v,acc fromats or leak shift or also each episode length
*/
package snn_pkg;

    `include "params.svh"     // folder given on the command line: -I runs/golden/clean
    // basically pastes that files text
    // write("params.svh", [
    //     f"localparam int N_TICKS   = 2037 = {T};",   (clean episode length; differs per episode)
    //     "localparam int N_IN      = 56;",
    //     "localparam int N_HID     = 64;",
    //     "localparam int N_OUT     = 7;",
    // # more configurable sizes:
    //     f"localparam int W_IN_W    = 16 = {fmt['w_in']['total']};   // w_in frac 6 = {fmt['w_in']['frac']}",
    //     f"localparam int V_W       = 24 = {fmt['v']['total']};   // v frac 12 = {fmt['v']['frac']}",
    //     f"localparam int W_OUT_W   = 16 = {fmt['w_out']['total']};   // w_out frac 16 = {fmt['w_out']['frac']}",
    //     f"localparam int ACC_W     = 24 = {fmt['acc']['total']};   // acc frac 16 = {fmt['acc']['frac']}",
    //     f"localparam int IN_SHIFT  = 6 = {fmt['v']['frac'] - fmt['w_in']['frac']};   // 12 - 6; w_in << IN_SHIFT into v's LSB",
    //     f"localparam int LEAK_SHIFT = 4 = {LEAK_SHIFT};",
    // ])

    // v range (24-bit signed)
    // int is 32 bits tho
    localparam int V_MAX = 2**(V_W-1) - 1;
    localparam int V_MIN = -(2**(V_W-1));
    // threshold = 1.0 in v units (v has 12 frac bit so 409)
    localparam int ONE = 1 << 12;          

    // round leak adds half an LSB of the shift before shifting: (v + 8) >>> 4
    localparam int LEAK_HALF = 1 << (LEAK_SHIFT - 1);   // 8

    // give each thing a given width and name so don't have to repeat fo reach type of var
    typedef logic signed [V_W-1 : 0] v_t;      // membrane, Q11.12
    typedef logic signed [W_IN_W-1 : 0] w_in_t;   // W_in ROM word, Q9.6
    typedef logic signed [W_OUT_W-1 : 0] w_out_t;  // W_out ROM word, frac 16
    typedef logic signed [ACC_W-1 : 0] acc_t;    // accumulator, Q7.16

    //states
    typedef enum logic [2:0] {
        IDLE, LEAK, WAIT_S, ADD, FIRE, OUT, DONE
    } state_t;
    // assertion later to ensure no go into 111 state


    function automatic v_t leak(v_t v);
        // v - ((v + HALF) >> LEAK_SHIFT)
         // signed arith right shift
         // adding to leak_half -- computes it to 32 bits, bit then cuts back to 24 bits
         // result is 25 bit adder as could have a carry -- can also widen it myself

        return v - ((v + LEAK_HALF) >>> LEAK_SHIFT);
    endfunction

    function automatic v_t add_in(v_t v, w_in_t w);
        // end up being per channel and per one weight and neuron vi pair
        // v[i] = sat(v[i] + W_in[e][i] << 6)
        logic signed [V_W:0] wider; // 25 bits so can be summed with v
        wider = w;
        wider  = v + (wider <<6);

        // satruation/limits
        if (wider > V_MAX ) return v_t'(V_MAX);
        else if (wider < V_MIN) return v_t'(V_MIN);
        else return v_t'(wider);

    endfunction

    function automatic acc_t acc_add(w_out_t w, acc_t acc, acc_t lim);
    // acc_new = acc + w_out[spike].sum(axis = 0)
    // acc is 24 bits
        logic signed [ACC_W:0] acc_wider; // 25 bits so can be summed with 2
        acc_wider = acc + w;

        // limits per each joint (87/12)
        if (acc_wider > lim ) return acc_t'(lim);
        else if (acc_wider < -lim) return acc_t'(-lim);
        else return acc_t'(acc_wider);
        
    endfunction



    // NY: output leak, once per tick at start: acc - (acc >>> ACC_SHIFT). ACC_SHIFT 0 = off (non-leaky).
    // Arithmetic shift = floor. |result| <= |acc| so it can't overflow or pass the clamp → no saturation needed.
    function automatic acc_t acc_leak(acc_t a);
        if (ACC_SHIFT == 0) return a;
        return a - (a >>> ACC_SHIFT);
    endfunction

endpackage