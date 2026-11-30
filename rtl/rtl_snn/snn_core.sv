// SNN core: one tick of snn_fixed.py in hardware.
// Per tick: start → LEAK → (ADD per event) → eot → FIRE → OUT → done. 
//Each pass = 64 neurons, 1 per clock, 2-stage pipeline.

module snn_core import snn_pkg::*; #(
    parameter string MEM_DIR = "runs/golden/clean/"   // folder with the .hex ROMs
) (
    input  logic              clk,
    input  logic              rst_n,      // sync, active low
    input  logic              start,      // new tick
    input  logic              ev_valid,
    input  logic [5:0]        ev_ch,      // channel 0..55
    output logic              ev_ready,   // high in WAIT: takes an event or eot
    input  logic              eot,        // end of tick
    output logic              done,       // tick finished
    output logic [N_HID-1:0]  spike,
    output acc_t [N_OUT-1:0]  acc
);

    // storage
    w_in_t  w_in_rom  [N_IN*N_HID];   // addr e*64 + i
    logic [N_OUT*W_OUT_W-1:0] w_out_row [N_HID];   // row n = 7 joints, joint j in bits [16j+15:16j]
    acc_t   acc_lim   [N_OUT];
    v_t     v_mem     [N_HID];

    initial begin
        $readmemh({MEM_DIR, "w_in.hex"},      w_in_rom);
        $readmemh({MEM_DIR, "w_out_row.hex"}, w_out_row);
        $readmemh({MEM_DIR, "acc_limit.hex"}, acc_lim);
    end

    // control
    state_t     state, next;
    logic [6:0] i;          // neuron counter, 64 = done issuing
    logic [5:0] e;          // current event's channel

    // pipeline regs (stage 1 → stage 2)
    logic       p_valid;
    logic [5:0] p_i;
    v_t         v_rd;
    w_in_t      w_rd;
    logic [N_OUT*W_OUT_W-1:0] wo_row;   // one read = whole row (no i*7 multiply)

    logic in_pass, pass_done;
    assign in_pass   = (state == LEAK) || (state == ADD) || (state == FIRE) || (state == OUT);
    assign pass_done = p_valid && (p_i == N_HID-1);   // last neuron written

    assign ev_ready = (state == WAIT_S);
    assign done     = (state == DONE);

    // next state
    always_comb begin
        next = state;
        case (state)
            IDLE:    if (start)     next = LEAK;
            LEAK:    if (pass_done) next = WAIT_S;
            WAIT_S:  if (ev_valid)  next = ADD;       // event wins over eot
                     else if (eot)  next = FIRE;
            ADD:     if (pass_done) next = WAIT_S;
            FIRE:    if (pass_done) next = OUT;
            OUT:     if (pass_done) next = DONE;
            DONE:                   next = IDLE;
            default:                next = IDLE;
        endcase
    end

    // state, counter, event latch
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            i     <= '0;
            e     <= '0;
        end else begin
            state <= next;
            if (next != state)               i <= '0;
            else if (in_pass && i < N_HID)   i <= i + 1;
            if (state == WAIT_S && ev_valid) e <= ev_ch;
        end
    end

    // datapath
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            p_valid <= 1'b0;
            for (int n = 0; n < N_HID; n++) v_mem[n] <= '0;
            spike   <= '0;
            acc     <= '0;
        end else begin
            // stage 1: read
            p_valid <= in_pass && (i < N_HID);
            p_i     <= i[5:0];
            v_rd    <= v_mem[i[5:0]];
            w_rd    <= w_in_rom[{e, i[5:0]}];
            wo_row  <= w_out_row[i[5:0]];

            // stage 2: compute + write back
            if (p_valid) begin
                case (state)
                    LEAK: v_mem[p_i] <= leak(v_rd);
                    ADD:  v_mem[p_i] <= add_in(v_rd, w_rd);
                    FIRE: begin
                        spike[p_i] <= (v_rd >= ONE);
                        v_mem[p_i] <= (v_rd >= ONE) ? v_t'(v_rd - ONE) : v_rd;
                    end
                    OUT: if (spike[p_i])
                        for (int j = 0; j < N_OUT; j++)
                            acc[j] <= acc_add(w_out_t'(wo_row[j*W_OUT_W +: W_OUT_W]), acc[j], acc_lim[j]);
                    default: ;
                endcase
            end
        end
    end

endmodule
