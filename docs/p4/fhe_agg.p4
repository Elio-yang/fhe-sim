/* fhe_agg.p4 -- SKETCH, NOT COMPILED (p4c is not installed on our server).
 *
 * In-network aggregation of CKKS residues for multi-GPU FHE (branch p4-switch,
 * simfhe/netsim/p4.py, assumptions A1-A6). Target: a Tofino-like PSA/TNA pipeline.
 * One aggregation packet carries 64 residues (32-bit words, 256 B payload) of one
 * RNS limb (prime index) for one slot of one collective.
 *
 *   F2: integer add of the P contributions (needs P * q < 2^32; q < 2^28, P <= 16)
 *   F3: only when asked (the mod flag, or P * q >= 2^32, e.g. P > 16): a second
 *       pass (recirculation) reduces the sum mod q[prime_idx]; the sum of P
 *       residues is below P q, so subtracting 4q, 2q, q when they fit (one
 *       compare-subtract per pipeline stage, log2 P stages) leaves it in [0, q).
 *       Default (F3 off, P <= 16): the last contribution's packet carries the raw
 *       32-bit sum straight to the multicast group, with no recirculation; the
 *       GPUs take it mod q.
 *   F4: zero-padding slots are never sent (the pad flag marks a skipped chunk)
 *   F1: the final sum (and AllGather data) leave through a multicast group
 *
 * Only adds, compares and conditional subtracts: no multiplier (F5 / F6 need one,
 * which a pure RMT pipeline does not have).
 */
#include <core.p4>
#include <tna.p4>

#define K 64             /* residues per packet (A4: 256 B payload) */
#define SLOTS 65536      /* 16 MiB of registers / (K x 4 B per slot) (A5) */
#define P_MAX 8

header fhe_agg_h {
    bit<16> coll_id;     /* collective call id (the host protocol's job id) */
    bit<16> slot;        /* aggregation slot (SwitchML pool index) */
    bit<8>  prime_idx;   /* RNS limb: which modulus q_j */
    bit<8>  count;       /* contributions summed so far */
    bit<1>  pad;         /* F4: chunk is zero padding, not sent */
    bit<1>  pass2;       /* F3: second (mod-reduce) pass after recirculation */
    bit<1>  mod;         /* F3 wanted: reduce mod q in the switch (P * q >= 2^32) */
    bit<5>  rsvd;
    bit<8>  nworkers;    /* P of this collective */
}

header residues_h {
    bit<32> r00; bit<32> r01; bit<32> r02; bit<32> r03;
    /* ... r04 .. r62 elided in the sketch ... */
    bit<32> r63;
}

struct headers_t { fhe_agg_h agg; residues_h res; }
struct meta_t    { bit<32> q; bit<8> seen; }

/* public moduli, installed by the control plane */
Register<bit<32>, bit<8>>(256) moduli;

/* one register array per residue lane (64 in the full program) */
Register<bit<32>, bit<16>>(SLOTS) acc00;
Register<bit<8>,  bit<16>>(SLOTS) counter;

control Ingress(inout headers_t hdr, inout meta_t meta,
                in ingress_intrinsic_metadata_t ig_md,
                in ingress_intrinsic_metadata_from_parser_t prsr_md,
                inout ingress_intrinsic_metadata_for_deparser_t dprsr_md,
                inout ingress_intrinsic_metadata_for_tm_t tm_md) {

    RegisterAction<bit<32>, bit<8>, bit<32>>(moduli) read_q = {
        void apply(inout bit<32> v, out bit<32> rv) { rv = v; }
    };

    /* F2: integer add; returns the running sum */
    RegisterAction<bit<32>, bit<16>, bit<32>>(acc00) add00 = {
        void apply(inout bit<32> v, out bit<32> rv) { v = v + hdr.res.r00; rv = v; }
    };
    /* F3 (second pass): one compare-subtract stage; the full program chains three
     * (4q, 2q, q) for P <= 8, here the last one */
    RegisterAction<bit<32>, bit<16>, bit<32>>(acc00) modq00 = {
        void apply(inout bit<32> v, out bit<32> rv) {
            if (v >= meta.q) { v = v - meta.q; }
            rv = v;
        }
    };
    RegisterAction<bit<8>, bit<16>, bit<8>>(counter) bump = {
        void apply(inout bit<8> v, out bit<8> rv) { v = v + 1; rv = v; }
    };

    action to_multicast(bit<16> grp) { tm_md.mcast_grp_a = grp; }  /* F1 */
    action recirculate() { hdr.agg.pass2 = 1; tm_md.ucast_egress_port = 68; }
    action drop_pkt() { dprsr_md.drop_ctl = 1; }

    table mcast_group {  /* coll_id -> the group's multicast tree */
        key = { hdr.agg.coll_id: exact; }
        actions = { to_multicast; drop_pkt; }
        size = 1024;
    }

    apply {
        if (!hdr.agg.isValid() || hdr.agg.pad == 1) { drop_pkt(); return; } /* F4 */
        meta.q = read_q.execute(hdr.agg.prime_idx);
        if (hdr.agg.pass2 == 0) {
            hdr.res.r00 = add00.execute(hdr.agg.slot);       /* F2, lane 0 */
            /* ... lanes 1 .. 63: add01 .. add63 ... */
            meta.seen = bump.execute(hdr.agg.slot);
            if (meta.seen != hdr.agg.nworkers) {
                drop_pkt();                                    /* absorbed */
            } else if (hdr.agg.mod == 1) {
                recirculate();                                 /* F3: pass 2 */
            } else {
                /* default (F3 off): raw sum out, no recirculation; reset the
                 * slot (not shown) */
                mcast_group.apply();                           /* F1: result out */
            }
        } else {
            hdr.res.r00 = modq00.execute(hdr.agg.slot);        /* F3, lane 0 */
            /* ... lanes 1 .. 63 ... ; then reset the slot (not shown) */
            mcast_group.apply();                               /* F1: result out */
        }
    }
}

/* Parser, egress (rewrite per-receiver header) and deparser omitted in the sketch. */
