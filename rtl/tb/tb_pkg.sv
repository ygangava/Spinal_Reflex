/*
tb_pkg: directed unit tests for the snn_pkg math (leak, add_in, acc_add) + the fire rule.

Verification idea (talk track):
  - Unit-level first: test the arithmetic alone, so a later core failure is "FSM/pipeline" not "math".
  - Directed = hand-picked inputs with known answers. Chosen at the EDGES, where bugs live:
      round leak stall points (7, -8), the ±2^23 extremes, threshold 4095 vs 4096,
      saturation in both directions, and the per-add vs end-saturation difference.
  - Expected values come from the Python golden model (leak, P1) or hand math (saturation).
  - Self-checking: every check compares and counts; the run ends with PASS / FAIL, never "look at waveforms".
  - Limit: directed tests only cover what I thought of → core-level replay (tb_core) + coverage next.

Run (from repo root):
  iverilog -g2012 -I runs/golden/clean -o rtl/build/tb_pkg.vvp rtl/rtl_snn/snn_pkg.sv rtl/tb/tb_pkg.sv && vvp rtl/build/tb_pkg.vvp
*/

module tb_pkg;
    import snn_pkg::*;

    int errors = 0;
    int checks = 0;

    // one comparison: count it, and print only on failure
    task automatic check(string name, longint got, longint exp);
        checks++;
        assert (got == exp)
            else begin
                errors++;
                $error("%s: got %0d, expected %0d", name, got, exp);
            end
    endtask

    // fire rule, written the same way as in snn_core (the core keeps it inline, not in the pkg).
    // A task, not a function: it has two results (spike + new v), and Icarus doesn't allow function outputs.
    task automatic fire(inout v_t v, output logic spike);
        spike = (v >= ONE);
        if (spike) v = v_t'(v - ONE);
    endtask

    v_t   v;
    logic s;
    int   k;
    int   spikes_got [$];                                   // queue: tick numbers where P1 spiked
    int   spikes_exp [$] = '{3, 7, 11, 15, 18, 22, 26, 30, 33, 37, 41, 45, 49, 52, 56};

    initial begin
        // ---------- leak: round leak v - ((v + 8) >>> 4) ----------
        check("leak 0",        leak(0),        0);
        check("leak 7",        leak(7),        7);          // stall: (7+8)>>4 = 0, never reaches 0
        check("leak 8",        leak(8),        7);
        check("leak -8",       leak(-8),      -8);          // stall on the negative side
        check("leak -9",       leak(-9),      -8);
        check("leak 4096",     leak(4096),     3840);       // 1.0 → 0.9375
        check("leak -4096",    leak(-4096),   -3840);
        check("leak V_MAX",    leak(v_t'(V_MAX)),  7864319);   // v + 8 must not wrap at the top
        check("leak V_MIN",    leak(v_t'(V_MIN)), -7864320);

        // ---------- fire edge: >= not > ----------
        v = 4095; fire(v, s); check("fire 4095 spike", s, 0); check("fire 4095 v", v, 4095);
        v = 4096; fire(v, s); check("fire 4096 spike", s, 1); check("fire 4096 v", v, 0);

        // ---------- P1: one neuron, constant input 19/64 ≈ 0.3, 60 ticks (same as Python test) ----------
        v = 0;
        for (k = 0; k < 60; k++) begin
            v = leak(v);
            v = add_in(v, 19);
            fire(v, s);
            if (s) spikes_got.push_back(k);
        end
        check("P1 spike count", spikes_got.size(), spikes_exp.size());
        foreach (spikes_exp[n])
            if (n < spikes_got.size()) check($sformatf("P1 spike #%0d tick", n), spikes_got[n], spikes_exp[n]);
        check("P1 final v", v, 3761);

        // ---------- add_in: saturate per add (the spec), not once at the end ----------
        // 32767*64 = 2097088; x5 = 10485440 → clamps at V_MAX on the 5th add; then -2097152
        v = 0;
        for (k = 0; k < 5; k++) v = add_in(v, 16'sd32767);
        check("add_in clamps at V_MAX", v, V_MAX);
        v = add_in(v, -16'sd32768);
        check("add_in after clamp", v, 6291455);              // end-saturation would give 8388288
        fire(v, s);
        check("add_in then fire", v, 6287359);
        v = 0;
        for (k = 0; k < 5; k++) v = add_in(v, -16'sd32768);
        check("add_in clamps at V_MIN", v, V_MIN);
        check("add_in normal", add_in(2812, 20), 4092);       // from the 9.0.9 hand example

        // ---------- acc_add: clamp to ±lim (per joint) ----------
        check("acc clamp +",    acc_add( 16'sd100, 24'sd990,  24'sd1000),  1000);
        check("acc clamp -",    acc_add(-16'sd100, -24'sd990, 24'sd1000), -1000);
        check("acc no clamp",   acc_add(-16'sd5,   24'sd0,    24'sd1000),   -5);
        check("acc exactly lim",acc_add( 16'sd10,  24'sd990,  24'sd1000),  1000);   // boundary: == lim is allowed
        check("acc real lim",   acc_add(16'sd32767, 24'sh3cb6f0, 24'sh3cb6f1), 24'sh3cb6f1);

        // ---------- report ----------
        if (errors == 0) $display("PASS  tb_pkg: %0d checks", checks);
        else             $display("FAIL  tb_pkg: %0d / %0d checks failed", errors, checks);
        $finish;
    end
endmodule
