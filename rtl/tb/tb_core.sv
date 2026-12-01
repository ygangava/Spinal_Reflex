/*
tb_core: golden-replay testbench for snn_core. Self-checking, cycle-accurate, bit-exact.

=== Verification plan (talk track) ===
DUT        : rtl/rtl_snn/snn_core.sv
Reference  : reflex_snn/snn_fixed.py (golden model). Its per-tick inputs and outputs were recorded by
             export_golden → runs/golden/<episode>/ (.hex files). The TB never computes expected values itself,
             so a bug shared by RTL and TB math can't hide (reference independence).
Pieces (UVM names in brackets; here they're tasks in one module because Icarus has no UVM/classes):
  driver     [driver]     : drive_tick() turns one tick's event counts into pin activity:
                            start pulse → events in channel order (valid/ready) → eot (valid/ready).
  monitor    [monitor]    : wait_done() waits for the done pulse, then samples spike, acc, and v (peeked).
  scoreboard [scoreboard] : compare() checks all three against the golden files EVERY tick.
                            Exact match (fixed point: no tolerance). Reports first mismatch with context.
  checkers   [assertions] : always-on protocol / range checks every clock (immediate asserts; SVA
                            equivalents in comments: Icarus can't run concurrent SVA).
  coverage   [covergroups]: hand counters of the interesting cases, printed with HOLE marks.
                            Passing means nothing for a case that was never exercised.
  perf                    : clocks per tick (latency number for the report).
End-of-test: reset check (episode boundary), then PASS / FAIL summary.

What each check catches (bug → caught by):
  wrong leak rounding, wrong >= , missing saturation   → scoreboard v (first), then spike/acc
  pipeline off-by-one (wrong neuron written)           → scoreboard v
  OUT pass adds wrong row / ignores spike              → scoreboard acc
  event lost or duplicated in the handshake            → event-count check (transactions in == out)
  FSM stuck / never finishes                           → watchdog
  illegal FSM state, X on outputs, acc beyond limit    → assertions
  golden-file bugs (found one: negative spike mask)    → scoreboard + $readmemh X → never trust the reference blindly

Run (episode chosen at compile time: ROMs and N_TICKS must come from the same folder):
  iverilog -g2012 -I runs/golden/clean -DGOLDEN_DIR=\"runs/golden/clean/\" -o rtl/build/tb_core.vvp \
      rtl/rtl_snn/snn_pkg.sv rtl/rtl_snn/snn_core.sv rtl/tb/tb_core.sv && vvp rtl/build/tb_core.vvp [+maxerr=N]
  (swap clean → dq0.001 for the noisy episode)
  Directed corner cases (scripts/golden_directed.py → runs/golden/directed), plus the valid+eot driver mode:
  iverilog ... -I runs/golden/directed -DGOLDEN_DIR=\"runs/golden/directed/\" ... && vvp rtl/build/tb_core.vvp +eot_with_last
*/

`ifndef GOLDEN_DIR
  `define GOLDEN_DIR "runs/golden/clean/"
`endif

module tb_core;
    import snn_pkg::*;

    // ---------------- clock, DUT ----------------
    logic clk = 0, rst_n = 0, start = 0, ev_valid = 0, eot = 0;
    logic [5:0] ev_ch = '0;
    logic ev_ready, done;
    logic [N_HID-1:0] spike;
    acc_t [N_OUT-1:0] acc;

    snn_core #(.MEM_DIR(`GOLDEN_DIR)) dut (.*);     // .* connects ports to same-named signals
    always #5 clk = ~clk;                           // 10 ns = 100 MHz

    // ---------------- golden data ----------------
    logic [7:0]       g_events [N_TICKS*N_IN];      // input: count on channel e at tick t → [t*56 + e]
    logic [N_HID-1:0] g_spike  [N_TICKS];           // expected spike mask
    acc_t             g_acc    [N_TICKS*N_OUT];     // expected acc after tick t → [t*7 + j]
    v_t               g_v      [N_TICKS*N_HID];     // expected v after tick t → [t*64 + i]

    // ---------------- scoreboard / perf state ----------------
    int max_err = 10;                               // stop printing details after this many (+maxerr=N)
    bit eot_with_last = 0;                          // +eot_with_last: driver mode for the valid+eot corner
    int err_spike = 0, err_acc = 0, err_v = 0, err_count = 0, err_assert = 0;
    int first_bad_tick = -1;
    int t;                                          // current tick
    int sent_this_tick, accepted_this_tick;         // event transactions: driver side vs DUT side
    int clk_count = 0, tick_start_clk;
    int clocks_max = 0, clocks_calm = -1;
    longint clocks_sum = 0;

    always @(posedge clk) clk_count++;

    // ================= DRIVER =================
    // Rule against TB/DUT races: drive with <= right after a clock edge; the DUT samples at the NEXT edge.
    // Reading ev_ready right after @(posedge clk) gives the value from BEFORE the edge's updates, i.e. the
    // value the DUT used at that edge → "valid && ready at this edge" = transferred.

    task automatic send_event(int ch);
        ev_valid <= 1'b1;
        ev_ch    <= ch[5:0];
        do @(posedge clk); while (!ev_ready);       // hold valid + data until the DUT is ready (handshake)
        ev_valid <= 1'b0;
        sent_this_tick++;
    endtask

    task automatic send_eot();
        eot <= 1'b1;
        do @(posedge clk); while (!ev_ready);       // eot also waits for ready, so it can't be lost while busy
        eot <= 1'b0;
    endtask

    // +eot_with_last: raise eot TOGETHER with the last event of the tick (both high in WAIT).
    // Spec: the event wins, eot stays high and is taken at the next WAIT. Covers the priority rule.
    task automatic drive_tick(int tk, int n_ev);
        int sent;
        sent = 0;
        sent_this_tick = 0;
        accepted_this_tick = 0;
        tick_start_clk = clk_count;
        start <= 1'b1;
        @(posedge clk);
        start <= 1'b0;
        // channel order 0..55, repeats back to back: event ORDER is part of the spec (per-add saturation)
        for (int ch = 0; ch < N_IN; ch++)
            for (int k = 0; k < g_events[tk*N_IN + ch]; k++) begin
                sent++;
                if (eot_with_last && sent == n_ev) eot <= 1'b1;   // eot rides along with the last event
                send_event(ch);
            end
        send_eot();                                 // eot already high in that mode: just waits for ready
    endtask

    // ================= MONITOR =================
    task automatic wait_done(int tk, int n_events);
        do @(posedge clk); while (!done);           // the global watchdog below catches a hang here
    endtask

    // Global watchdog: bounds the WHOLE tick (driver handshakes + wait for done), not just wait_done.
    // Lesson from bug injection: with "eot beats event" the DUT skipped the event, so the driver waited forever
    // for an ev_ready that never came. A watchdog only inside wait_done never got the chance to fire → TB hung.
    // A tick needs ~66 × events + 3 × 65 clocks; far beyond that means something is stuck.
    int  tick_limit = 0;                            // set per tick in the test loop; 0 = no tick running
    always @(posedge clk)
        if (tick_limit > 0 && clk_count - tick_start_clk > tick_limit)
            $fatal(1, "WATCHDOG tick %0d: not done after %0d clocks (state=%s, ev_valid=%b, eot=%b)",
                   t, clk_count - tick_start_clk, dut.state.name(), ev_valid, eot);

    // ================= SCOREBOARD =================
    task automatic report_first(int tk);
        if (first_bad_tick >= 0) return;
        first_bad_tick = tk;
        $write("  first bad tick %0d, its events:", tk);
        for (int ch = 0; ch < N_IN; ch++)
            if (g_events[tk*N_IN + ch] != 0) $write(" ch%0d×%0d", ch, g_events[tk*N_IN + ch]);
        $write("\n");
    endtask

    task automatic compare(int tk);
        int n_bad = err_spike + err_acc + err_v + err_count;
        if (spike !== g_spike[tk]) begin                       // !== : X counts as a mismatch
            err_spike++;
            report_first(tk);
            if (n_bad < max_err) $display("  t%0d spike got %h exp %h (diff bits %h)",
                                          tk, spike, g_spike[tk], spike ^ g_spike[tk]);
        end
        for (int j = 0; j < N_OUT; j++)
            if (acc[j] !== g_acc[tk*N_OUT + j]) begin
                err_acc++;
                report_first(tk);
                if (n_bad < max_err) $display("  t%0d acc[%0d] got %0d (%f) exp %0d (%f)", tk, j,
                    acc[j], $itor(acc[j]) / 65536.0, g_acc[tk*N_OUT + j], $itor(g_acc[tk*N_OUT + j]) / 65536.0);
            end
        for (int i = 0; i < N_HID; i++)
            if (dut.v_mem[i] !== g_v[tk*N_HID + i]) begin       // white-box peek: catches bugs before they reach outputs
                err_v++;
                report_first(tk);
                if (n_bad < max_err) $display("  t%0d v[%0d] got %0d (%f) exp %0d (%f)", tk, i,
                    dut.v_mem[i], $itor(dut.v_mem[i]) / 4096.0, g_v[tk*N_HID + i], $itor(g_v[tk*N_HID + i]) / 4096.0);
            end
        if (accepted_this_tick != sent_this_tick) begin         // transactions in == transactions consumed
            err_count++;
            report_first(tk);
            $display("  t%0d events: sent %0d, DUT accepted %0d", tk, sent_this_tick, accepted_this_tick);
        end
    endtask

    // ================= CHECKERS (assertions, every clock) =================
    logic done_q = 0, ev_valid_q = 0, ev_ready_q = 0;
    logic [5:0] ev_ch_q;
    acc_t [N_OUT-1:0] acc_q; logic [N_HID-1:0] spike_q; logic q_ok = 0;   // last clock's outputs (for A7)

    always @(posedge clk) begin
        if (rst_n) begin
            // A1 legal FSM state (enum has 7 values in 3 bits; 7 is illegal)
            //    SVA: assert property (@(posedge clk) disable iff (!rst_n) dut.state != 3'd7);
            assert (dut.state <= DONE) else begin err_assert++; $error("A1 illegal state %0d", dut.state); end

            // A2 no X/Z on outputs after reset
            //    SVA: assert property (@(posedge clk) disable iff (!rst_n) !$isunknown({ev_ready, done, spike, acc}));
            //    (checked per signal: Icarus misreports $isunknown on this concatenation)
            assert (!$isunknown(ev_ready) && !$isunknown(done) && !$isunknown(spike) && !$isunknown(acc))
                else begin err_assert++; $error("A2 X on outputs"); end

            // A3 done is a 1-clock pulse
            //    SVA: assert property (@(posedge clk) disable iff (!rst_n) done |=> !done);
            assert (!(done && done_q)) else begin err_assert++; $error("A3 done held 2 clocks"); end

            // A4 handshake stability: once valid is up and not yet accepted, valid and data must hold
            //    SVA: assert property (@(posedge clk) disable iff (!rst_n)
            //                          ev_valid && !ev_ready |=> ev_valid && $stable(ev_ch));
            if (ev_valid_q && !ev_ready_q)
                assert (ev_valid && ev_ch == ev_ch_q) else begin err_assert++; $error("A4 event dropped/changed before ready"); end

            // A5 acc never beyond its joint limit
            //    SVA: assert property (@(posedge clk) acc[j] <= dut.acc_lim[j] && acc[j] >= -dut.acc_lim[j]);
            for (int j = 0; j < N_OUT; j++)
                assert (acc[j] <= dut.acc_lim[j] && acc[j] >= -dut.acc_lim[j])
                    else begin err_assert++; $error("A5 acc[%0d]=%0d beyond ±%0d", j, acc[j], dut.acc_lim[j]); end

            // A6 ready only when the core can use it (WAIT state)
            //    SVA: assert property (@(posedge clk) ev_ready |-> dut.state == WAIT_S);
            assert (!ev_ready || dut.state == WAIT_S) else begin err_assert++; $error("A6 ready outside WAIT"); end

            // A7 outputs hold between ticks: while IDLE, spike and acc must not change (the consumer may read them
            //    any time after done). Added after bug injection: "acc leak in DONE" gave identical values AT done
            //    but changed acc between ticks, which the done-sampled scoreboard can't see.
            //    SVA: assert property (@(posedge clk) disable iff (!rst_n) dut.state == IDLE |-> $stable({spike, acc}));
            if (q_ok && dut.state == IDLE)
                assert (acc === acc_q && spike === spike_q) else begin err_assert++; $error("A7 outputs changed between ticks"); end

            // count accepted events (DUT side of the transaction check in compare)
            if (ev_valid && ev_ready) accepted_this_tick++;
        end
        done_q     <= done;
        ev_valid_q <= ev_valid;
        ev_ready_q <= ev_ready;
        ev_ch_q    <= ev_ch;
        acc_q <= acc; spike_q <= spike; q_ok <= rst_n;
    end

    // ================= COVERAGE (hand-written covergroup) =================
    // covergroup equivalent:  coverpoint n_events { bins b[] = {0, 1, [2:3], [4:7], [8:$]}; } etc.
    int cov_state [7];                  // clocks spent in each FSM state
    int cov_ev_bins [5];                // ticks with 0 / 1 / 2-3 / 4-7 / 8+ events
    int cov_sp_bins [4];                // ticks with 0 / 1 / 2-3 / 4+ spikes
    int cov_repeat = 0;                 // ticks where some channel fired more than once
    int cov_back2back = 0;              // ADD → WAIT → ADD (consecutive events)
    int cov_v_sat_pos = 0, cov_v_sat_neg = 0;      // ADD writes that saturated at +2^23-1 / -2^23
    int cov_acc_clamp_pos = 0, cov_acc_clamp_neg = 0;  // OUT adds that hit +lim / -lim
    int cov_v_at_one = 0;
    int cov_skip_leak = 0, cov_skip_tick = 0;   // calm-tick skip: LEAK skipped / whole tick skipped
    int cov_skip_after_spike = 0;               // a skipped tick right after a tick that spiked (spike must clear)
    int cov_aleak_dec = 0, cov_aleak_stall = 0;  // acc leak (ACC_SHIFT != 0): joint values it moved / nonzero it can't move
    int cov_aleak_neg = 0, cov_aleak_skip = 0;   // ... moved a negative acc / moved acc on a fully skipped tick
    logic aleak_moved = 0;                       // the leak changed acc at this tick's start
    int cov_eot_with_valid = 0;         // ev_valid and eot together (priority rule)
    logic [N_HID-1:0] cov_neurons_fired = '0;
    int max_events = 0;
    state_t prev_state;
    longint cov_tmp;                    // scratch for unsaturated sums (declared here: Icarus has no `automatic` in always)

    always @(posedge clk) if (rst_n) begin
        cov_state[dut.state]++;
        if (dut.state == ADD && prev_state == WAIT_S && cov_state[ADD] > 1) cov_back2back++;
        if (ev_valid && eot && ev_ready) cov_eot_with_valid++;
        if (prev_state == IDLE && dut.state == WAIT_S) cov_skip_leak++;
        if (prev_state == WAIT_S && dut.state == DONE) begin cov_skip_tick++; if (aleak_moved) cov_aleak_skip++; end
        if (ACC_SHIFT != 0 && dut.state == IDLE && start) begin           // acc leak happens this clock
            aleak_moved <= 0;
            for (int j = 0; j < N_OUT; j++)
                if (acc_leak(acc[j]) != acc[j]) begin
                    cov_aleak_dec++; aleak_moved <= 1; if (acc[j] < 0) cov_aleak_neg++;
                end else if (acc[j] != 0) cov_aleak_stall++;
        end
        if (dut.state == WAIT_S && eot && !ev_valid && dut.skip_rest && |spike) cov_skip_after_spike++;
        // white-box: peek the pipeline to see corner cases happen inside the core
        if (dut.p_valid && dut.state == ADD) begin
            cov_tmp = longint'(dut.v_rd) + (longint'(dut.w_rd) <<< IN_SHIFT);
            if (cov_tmp > V_MAX) cov_v_sat_pos++;
            if (cov_tmp < V_MIN) cov_v_sat_neg++;
        end
        if (dut.p_valid && dut.state == FIRE && dut.v_rd == ONE) cov_v_at_one++;
        if (dut.p_valid && dut.state == OUT && dut.spike[dut.p_i])
            for (int j = 0; j < N_OUT; j++) begin
                cov_tmp = longint'(dut.acc[j]) + longint'(w_out_t'(dut.wo_row[j*W_OUT_W +: W_OUT_W]));
                if (cov_tmp >  dut.acc_lim[j])          cov_acc_clamp_pos++;
                if (cov_tmp < -longint'(dut.acc_lim[j])) cov_acc_clamp_neg++;
            end
        prev_state <= dut.state;
    end

    task automatic sample_tick_cov(int tk, int n_ev);
        int n_sp = $countones(spike);
        cov_ev_bins[n_ev == 0 ? 0 : n_ev == 1 ? 1 : n_ev < 4 ? 2 : n_ev < 8 ? 3 : 4]++;
        cov_sp_bins[n_sp == 0 ? 0 : n_sp == 1 ? 1 : n_sp < 4 ? 2 : 3]++;
        for (int ch = 0; ch < N_IN; ch++) if (g_events[tk*N_IN + ch] > 1) begin cov_repeat++; break; end
        cov_neurons_fired |= spike;
        if (n_ev > max_events) max_events = n_ev;
    endtask

    function automatic string hole(longint n);
        return n == 0 ? "   <-- HOLE" : "";
    endfunction

    task automatic print_coverage();
        string names [7] = '{"IDLE", "LEAK", "WAIT", "ADD", "FIRE", "OUT", "DONE"};
        $display("---- coverage ----");
        for (int s = 0; s < 7; s++) $display("  state %-5s %8d clocks%s", names[s], cov_state[s], hole(cov_state[s]));
        $display("  events/tick  0:%0d  1:%0d  2-3:%0d  4-7:%0d  8+:%0d%s  (max %0d)", cov_ev_bins[0], cov_ev_bins[1],
                 cov_ev_bins[2], cov_ev_bins[3], cov_ev_bins[4], hole(cov_ev_bins[4]), max_events);
        $display("  spikes/tick  0:%0d  1:%0d  2-3:%0d  4+:%0d%s", cov_sp_bins[0], cov_sp_bins[1], cov_sp_bins[2],
                 cov_sp_bins[3], hole(cov_sp_bins[3]));
        $display("  neurons that ever fired   %0d / %0d (neuron 63: %0d)", $countones(cov_neurons_fired), N_HID,
                 cov_neurons_fired[N_HID-1]);
        $display("  ticks with repeated ch    %0d%s", cov_repeat, hole(cov_repeat));
        $display("  back-to-back events       %0d%s", cov_back2back, hole(cov_back2back));
        $display("  v saturation + / -        %0d%s / %0d%s", cov_v_sat_pos, hole(cov_v_sat_pos), cov_v_sat_neg, hole(cov_v_sat_neg));
        $display("  acc clamp + / -           %0d%s / %0d%s", cov_acc_clamp_pos, hole(cov_acc_clamp_pos),
                 cov_acc_clamp_neg, hole(cov_acc_clamp_neg));
        $display("  v exactly at threshold    %0d%s", cov_v_at_one, hole(cov_v_at_one));
        $display("  ev_valid && eot together  %0d%s", cov_eot_with_valid, hole(cov_eot_with_valid));
        $display("  calm skip: LEAK skipped   %0d%s", cov_skip_leak, hole(cov_skip_leak));
        $display("  calm skip: whole tick     %0d%s", cov_skip_tick, hole(cov_skip_tick));
        if (ACC_SHIFT != 0) begin
            $display("  acc leak (>>> %0d): moved %0d%s, negative %0d%s, floor stall %0d%s, on skipped tick %0d%s",
                     ACC_SHIFT, cov_aleak_dec, hole(cov_aleak_dec), cov_aleak_neg, hole(cov_aleak_neg),
                     cov_aleak_stall, hole(cov_aleak_stall), cov_aleak_skip, hole(cov_aleak_skip));
        end
        $display("  calm skip after spikes    %0d%s", cov_skip_after_spike, hole(cov_skip_after_spike));
    endtask

    // ================= TEST =================
    int n_ev, clocks, nz;
    string csv_path;
    int csv_fd = 0;                                 // +csv=<file>: per-tick log (tick, events, spikes, clocks)
    initial begin
        void'($value$plusargs("maxerr=%d", max_err));
        if ($value$plusargs("csv=%s", csv_path)) begin
            csv_fd = $fopen(csv_path, "w");
            $fwrite(csv_fd, "tick,events,spikes,clocks\n");
        end
        eot_with_last = $test$plusargs("eot_with_last");
        $readmemh({`GOLDEN_DIR, "events.hex"}, g_events);
        $readmemh({`GOLDEN_DIR, "spike.hex"},  g_spike);
        $readmemh({`GOLDEN_DIR, "acc.hex"},    g_acc);
        $readmemh({`GOLDEN_DIR, "v.hex"},      g_v);
        $display("tb_core: %s, %0d ticks", `GOLDEN_DIR, N_TICKS);

        // reset (synchronous, active low): hold 2 clocks
        rst_n <= 1'b0;
        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        @(posedge clk);

        for (t = 0; t < N_TICKS; t++) begin
            n_ev = 0;               // assign, don't initialize in a declaration: `int n_ev = 0;` inside a
                                    // loop is STATIC (set once, not every tick) — a classic SV trap
            for (int ch = 0; ch < N_IN; ch++) n_ev += g_events[t*N_IN + ch];
            tick_limit = 70 * (n_ev + 4) + 100;     // each event = 65 ADD + 1 WAIT (+ margin); 65 was too tight at 255 events
            drive_tick(t, n_ev);
            wait_done(t, n_ev);
            compare(t);
            sample_tick_cov(t, n_ev);
            tick_limit = 0;
            clocks = clk_count - tick_start_clk;
            clocks_sum += clocks;
            if (clocks > clocks_max) clocks_max = clocks;
            if (n_ev == 0 && clocks_calm < 0) clocks_calm = clocks;
            if (csv_fd) $fwrite(csv_fd, "%0d,%0d,%0d,%0d\n", t, n_ev, $countones(spike), clocks);
        end
        if (csv_fd) $fclose(csv_fd);

        // episode boundary: reset must clear v, acc, spike and return to IDLE
        rst_n <= 1'b0;
        @(posedge clk);
        @(posedge clk);
        begin
            nz = 0;
            for (int i = 0; i < N_HID; i++) if (dut.v_mem[i] !== '0) nz++;
            assert (nz == 0 && acc === '0 && spike === '0 && dut.state == IDLE)
                else begin err_assert++; $error("reset did not clear state (%0d nonzero v)", nz); end
        end

        print_coverage();
        $display("---- perf (100 MHz) ----");
        $display("  clocks/tick: calm %0d, mean %.1f, max %0d (= %.2f us of a 1000 us tick)",
                 clocks_calm, real'(clocks_sum) / N_TICKS, clocks_max, clocks_max * 0.01);
        $display("---- result ----");
        if (err_spike + err_acc + err_v + err_count + err_assert == 0)
            $display("PASS  %0d ticks bit-exact (spike, acc, v), 0 assertion failures", N_TICKS);
        else
            $display("FAIL  spike %0d, acc %0d, v %0d, event-count %0d, assertions %0d; first bad tick %0d",
                     err_spike, err_acc, err_v, err_count, err_assert, first_bad_tick);
        $finish;
    end
endmodule
