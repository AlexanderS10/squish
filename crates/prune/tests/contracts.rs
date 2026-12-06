use common::QuerySet;
use prune::{
    Arm, PtCounts, PtHeader, Rho,
    hash::{posting_hash, splitmix64},
};
use std::io::Cursor;

#[test]
fn hash_vectors() {
    // Python 3: mask each add/multiply with (1 << 64) - 1; call the independent
    // SplitMix calculation with 0 and with 13 ^ ((1 << 32) | 2).
    assert_eq!(splitmix64(0), 0xe220_a839_7b1d_cdaf);
    assert_eq!(posting_hash(13, 1, 2), 0x6df0_d1dd_0a5d_a878);
}

#[test]
fn rho_is_validated_and_exact_for_large_posting_counts() {
    assert!("101".parse::<Rho>().is_err());
    assert!("-1".parse::<Rho>().is_err());
    assert!("15.5".parse::<Rho>().is_err());
    assert_eq!("075".parse::<Rho>().unwrap().percent(), 75);
    assert_eq!(
        Rho::new(75).unwrap().retained(u64::MAX),
        13_835_058_055_282_163_711
    );
    assert_eq!(Rho::new(75).unwrap().removed(7), 2);
    assert_eq!(Rho::new(100).unwrap().retained(u64::MAX), u64::MAX);
    assert_eq!(Rho::new(0).unwrap().removed(u64::MAX), u64::MAX);
}

#[test]
fn golden_factor_and_priority_bits() {
    let pt = PtCounts {
        n: 12,
        counts: vec![(0, 4), (2, 9)],
        qsum: Some(vec![(0, 7.25), (2, 11.5)]),
    };
    // Independently computed with Python 3: use 5/13, 13/5, math.sqrt(13/5),
    // 10/3 and 7.25/4 (unseen qw is (7.25+11.5)/(4+9)), with n_t 4, 0, 9 in
    // term order; then struct.pack(">d", f).hex() and pack f * 1.375 likewise.
    for (arm, factors, priorities) in [
        (
            Arm::Am1,
            [
                0x3fd8_9d89_d89d_89d9,
                0x3fb3_b13b_13b1_3b14,
                0x3fe8_9d89_d89d_89d9,
            ],
            [
                0x3fe0_ec4e_c4ec_4ec5,
                0x3fbb_13b1_3b13_b13c,
                0x3ff0_ec4e_c4ec_4ec5,
            ],
        ),
        (
            Arm::A0,
            [0x3ff0_0000_0000_0000; 3],
            [0x3ff6_0000_0000_0000; 3],
        ),
        (
            Arm::A0p5,
            [
                0x3ff9_cc99_ff02_c481,
                0x400c_d82b_4461_59f3,
                0x3ff2_3e28_9628_0f23,
            ],
            [
                0x4001_bca9_df51_e719,
                0x4013_d49d_bf02_edd7,
                0x3ff9_1577_ce77_14d0,
            ],
        ),
        (
            Arm::A1,
            [
                0x4004_cccc_cccc_cccd,
                0x402a_0000_0000_0000,
                0x3ff4_cccc_cccc_cccd,
            ],
            [
                0x400c_9999_9999_999a,
                0x4031_e000_0000_0000,
                0x3ffc_9999_9999_999a,
            ],
        ),
        (
            Arm::Df,
            [
                0x400a_aaaa_aaaa_aaab,
                0x3ff6_db6d_b6db_6db7,
                0x3ff0_0000_0000_0000,
            ],
            [
                0x4012_5555_5555_5556,
                0x3fff_6db6_db6d_b6dc,
                0x3ff6_0000_0000_0000,
            ],
        ),
        (
            Arm::Qw,
            [
                0x3ffd_0000_0000_0000,
                0x3ff7_13b1_3b13_b13b,
                0x3ff4_71c7_1c71_c71c,
            ],
            [
                0x4003_f000_0000_0000,
                0x3fff_bb13_b13b_13b1,
                0x3ffc_1c71_c71c_71c6,
            ],
        ),
    ] {
        assert_eq!(arm.token().parse::<Arm>().unwrap(), arm);
        let actual = arm.factors(&[3, 7, 0], 10, &pt).unwrap();
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            factors
        );
        assert_eq!(
            actual
                .iter()
                .map(|x| (x * f64::from(1.375f32)).to_bits())
                .collect::<Vec<_>>(),
            priorities
        );
    }
    assert!("a0c".parse::<Arm>().is_err());
}

#[test]
fn integer_to_f64_boundaries_and_missing_qsum() {
    let mut counts = PtCounts {
        n: (1 << 53) - 2,
        counts: vec![],
        qsum: None,
    };
    assert_eq!(
        Arm::A1.factors(&[1], 1, &counts).unwrap(),
        vec![((1u64 << 53) - 1) as f64]
    );
    counts.n += 1;
    for arm in [Arm::A1, Arm::A0p5, Arm::Am1] {
        assert!(arm.factors(&[1], 1, &counts).is_err());
    }
    // The df table must sum to P (review F7), so the boundary P is split over two terms.
    let p = (1u64 << 53) - 1;
    assert_eq!(
        Arm::Df.factors(&[1, p - 1], p, &counts).unwrap()[0],
        p as f64
    );
    assert!(Arm::Df.factors(&[1, p], p + 1, &counts).is_err());
    assert!(Arm::Qw.factors(&[1], 1, &counts).is_err());
}

fn header() -> PtHeader {
    PtHeader {
        format_version: "1".into(),
        model: "splade".into(),
        n: "3".into(),
        qids_sha256: "a".repeat(64),
        payload_sha256: "b".repeat(64),
        payload_qids_sha256: "c".repeat(64),
        ptset_meta_sha256: "d".repeat(64),
        vocab_sha256: "e".repeat(64),
    }
}

#[test]
fn pt_dedup_and_roster_order() {
    let mut qs = QuerySet::new();
    qs.push(
        "first",
        [(1, 1.0), (1, 0.5), (0, f32::from_bits(0x5a00_0000))],
    );
    qs.qids.push("second".into());
    qs.terms.push(vec![(1, 2.0), (0, 1.0), (1, 0.5)]);
    qs.push("third", [(0, 1.0)]);
    qs.push("empty", []);
    let counts = PtCounts::from_queryset(&qs, 3, true).unwrap();
    assert_eq!(counts.n, 4);
    assert_eq!(counts.counts, vec![(0, 3), (1, 2)]);
    assert_eq!(counts.n_t(2), 0);
    assert_eq!(
        counts.qsum.unwrap(),
        vec![(0, f64::from(f32::from_bits(0x5a00_0000))), (1, 4.0)]
    );
    assert!(
        PtCounts::from_queryset(&qs, 3, false)
            .unwrap()
            .qsum
            .is_none()
    );
    qs.push("first", []);
    assert!(PtCounts::from_queryset(&qs, 3, false).is_err());
}

#[test]
fn tsv_round_trip_and_refusals() {
    let mut counts = PtCounts {
        n: 3,
        counts: vec![(0, 2), (3, 1)],
        qsum: Some(vec![
            (0, f64::from_bits(0x3fec_1234_5678_9abc)),
            (3, f64::from_bits(1)),
        ]),
    };
    for with_qsum in [true, false] {
        if !with_qsum {
            counts.qsum = None;
        }
        let mut buf = Vec::new();
        counts.write_tsv(&mut buf, &header(), 4).unwrap();
        let (actual_header, actual) = PtCounts::read_tsv(Cursor::new(buf), 4).unwrap();
        assert_eq!(actual_header, header());
        assert_eq!(actual, counts);
        assert_eq!(
            actual
                .qsum
                .map(|v| v.iter().map(|x| x.1.to_bits()).collect::<Vec<_>>()),
            counts
                .qsum
                .as_ref()
                .map(|v| v.iter().map(|x| x.1.to_bits()).collect::<Vec<_>>()),
        );
    }
    let mut header_bytes = Vec::new();
    PtCounts {
        n: 3,
        counts: vec![],
        qsum: None,
    }
    .write_tsv(&mut header_bytes, &header(), 4)
    .unwrap();
    let header_text = String::from_utf8(header_bytes).unwrap();
    for bad in [
        "2\t1\n0\t1\n",
        "0\t1\n0\t1\n",
        "4\t1\n",
        "0\t4\n",
        "0\t0\n",
        "0\t1\t7ff8000000000000\n",
        "0\t1\t7ff0000000000000\n",
        "0\t1\t0000000000000000\n",
        "0\t1\tbff0000000000000\n",
        "0\t1\t0000000000000001\n1\t1\n",
        "0\t1\txyz\n",
        // Review F4: signs and redundant zeros are not canonical.
        "+0\t1\n",
        "0\t+1\n",
        "00\t1\n",
        "0\t1\t+000000000000001\n",
        // Chunk B review (Sol F8): one canonical grammar, lowercase hex only.
        "0\t1\t3FF0000000000000\n",
    ] {
        assert!(
            PtCounts::read_tsv(Cursor::new(format!("{header_text}{bad}")), 4).is_err(),
            "{bad:?}"
        );
    }
    for line in header_text.lines() {
        let without_key = header_text.replace(&format!("{line}\n"), "");
        assert!(
            PtCounts::read_tsv(Cursor::new(without_key), 4).is_err(),
            "{line}"
        );
    }
}

#[test]
fn df_arm_needs_the_original_df_table() {
    // Review F7: a pruned df table with the original P is refused.
    let pt = PtCounts {
        n: 1,
        counts: vec![],
        qsum: None,
    };
    assert!(Arm::Df.factors(&[2, 3], 5, &pt).is_ok());
    assert!(Arm::Df.factors(&[2, 2], 5, &pt).is_err());
}

#[test]
fn read_errors_are_not_masked_as_missing_header() {
    struct Failing;
    impl std::io::Read for Failing {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("disk on fire"))
        }
    }
    let err = PtCounts::read_tsv(std::io::BufReader::new(Failing), 4).unwrap_err();
    assert!(format!("{err:#}").contains("disk on fire"), "{err:#}");
}
