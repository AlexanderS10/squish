//! Wire bytes, pricing and independent source round trips.

use super::*;
use crate::codebook::Midpoint;
use crate::testutil::toy_grid;
use common::tmp::TempDir;
use index::lsx::{CountingSink, FileSink, block_docid_width, is_verified, verify, verify_with};
use index::{ForwardCsr, invert, rinv};
use std::fs;

fn toy() -> (GridIndex, TermCodebooks) {
    let mut rows = vec![Vec::new(); 102];
    for (doc, weight) in [
        (0, 1.0),
        (1, 1.0),
        (5, 2.0),
        (6, 3.0),
        (100, 3.0),
        (101, 1.0),
    ] {
        rows[doc].push((0, weight));
    }
    rows[7].push((1, 4.0));
    rows[8].push((512, 8.0));
    let grid = GridIndex::from_inverted(invert(&ForwardCsr::from_docs(&rows, 513))).unwrap();
    let mut cbs = TermCodebooks::global_only(
        Codebook::from_points(vec![1.0, 2.0, 3.0, 4.0], Midpoint::Arithmetic).unwrap(),
    );
    cbs.local
        .insert(1, Codebook::new(vec![4.0], vec![]).unwrap());
    cbs.local
        .insert(512, Codebook::new(vec![4.0, 8.0], vec![6.0]).unwrap());
    (grid, cbs)
}

fn expected_toy(packing: Packing) -> Vec<u8> {
    // V=513: 8208-byte lexicon, map begins at 8272, then a 65-byte bitmap
    // and two unaligned u32 samples followed by seven zero bytes.
    let (flags, term1_offset, tail_offset) = match packing {
        Packing::Fixed => (2, 24, 35),
        Packing::Adaptive => (3, 25, 36),
    };
    let mut bytes = b"LSRLSX01".to_vec();
    bytes.extend_from_slice(&[
        1,
        0,
        flags,
        0,
        4,
        0,
        3,
        0, // version, flags, block, b, reserved
        102,
        0,
        0,
        0,
        1,
        2,
        0,
        0, // num_docs, V
        8,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        2,
        0,
        0,
        0, // postings, local rows
        0x50,
        0x20,
        0,
        0,
        0,
        0,
        0,
        0, // map:      8272
        0xa0,
        0x20,
        0,
        0,
        0,
        0,
        0,
        0, // rows:     8352
        0,
        0x21,
        0,
        0,
        0,
        0,
        0,
        0, // postings: 8448
        0,
        0,
        0,
        0, // reserved
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        6,
        0,
        0,
        0,
        0,
        0,
        0x40,
        0x40, // term 0
        term1_offset,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0x80,
        0x40, // term 1
    ]);
    let empty = [tail_offset, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for _ in 2..512 {
        bytes.extend_from_slice(&empty);
    }
    bytes.extend_from_slice(&[tail_offset, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0x41]);
    bytes.push(2); // term 1 bit
    bytes.extend_from_slice(&[0; 63]);
    bytes.push(1); // term 512 bit
    bytes.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 0]);
    bytes.extend_from_slice(&[0; 7]);
    bytes.extend_from_slice(&[
        0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40, 0, 0, 0x80, 0x40, // global
    ]);
    bytes.extend_from_slice(&[0; 16]);
    bytes.extend_from_slice(&[0, 0, 0x80, 0x40]); // local 1
    bytes.extend_from_slice(&[0; 28]);
    bytes.extend_from_slice(&[0, 0, 0x80, 0x40, 0, 0, 0, 0x41]); // local 512
    bytes.extend_from_slice(&[0; 24]);
    let lists: &[u8] = match packing {
        Packing::Fixed => &[
            6, 0, 0, 0, 0, 0, 0, 0, 2, // docids [0,1,5,6], max gap 3
            101, 0, 0, 0, 3, 0, 0, 0, 7, // prev 6, gaps [93,0], 2 postings
            0x30, 0x40, 0x04, 0x5d, 0, 2, // term 0 block payloads
            7, 0, 0, 0, 0, 0, 0, 0, 3, 7, 0, 8, 0, 0, 0, 0, 0, 0, 0, 4, 8, 1,
        ],
        Packing::Adaptive => &[
            6, 0, 0, 0, 0, 0, 0, 0, 2, 2, 101, 0, 0, 0, 2, 0, 0, 0, 7, 2, 0x30, 0x90, 0x5d, 0, 2,
            7, 0, 0, 0, 0, 0, 0, 0, 3, 0, 7, 8, 0, 0, 0, 0, 0, 0, 0, 4, 1, 8, 1,
        ],
    };
    bytes.extend_from_slice(lists);
    bytes
}

#[test]
fn toy_file_matches_hand_computed_wire_bytes() {
    let (grid, cbs) = toy();
    let opts = Materialize {
        bits: 3,
        block: 4,
        per_term_scope: true,
        vocab_bytes: 100,
    };
    let model = opts
        .space(
            &grid,
            &cbs,
            &space::docid_space(&grid, 4),
            &BlockMaxLevels::build(&grid, 4),
        )
        .unwrap();
    let dir = TempDir::new("lsx-wire");
    for packing in [Packing::Fixed, Packing::Adaptive] {
        let path = dir.path().join(packing.suffix());
        let (_, bytes) = opts
            .write(&grid, &cbs, packing, FileSink::create(&path).unwrap())
            .unwrap();
        let raw = fs::read(&path).unwrap();
        let expected = expected_toy(packing);
        assert_eq!(raw.len(), expected.len());
        for (i, (&actual, &want)) in raw.iter().zip(&expected).enumerate() {
            assert_eq!(actual, want, "wrong byte at offset {i}");
        }
        assert_eq!(bytes.header, 71);
        assert_eq!(bytes.cb_map, 73);
        check_space(bytes, &model, packing).unwrap();
        assert!(!is_verified(&path).unwrap());
        let index = verify(&path).unwrap();
        assert!(is_verified(&path).unwrap());
        assert_eq!(index.points(0), Some(&[1.0, 2.0, 3.0, 4.0][..]));
        assert_eq!(index.points(1), Some(&[4.0][..]));
        assert_eq!(index.points(512), Some(&[4.0, 8.0][..]));
        assert_eq!(index.list(511).unwrap().df, 0);
        assert_eq!(index.component_bytes(100), bytes);
        opts.check_round_trip(&index, &grid, &cbs).unwrap();
    }
}

#[test]
fn random_grid_matches_counter_file_model_and_source() {
    let dir = TempDir::new("lsx-random-grid");
    for (seed, terms) in [(71, 19), (72, 47), (73, 517)] {
        let (mut grid, _) = toy_grid(seed, 2000, terms);
        if seed == 73 {
            grid.num_docs += 1 << 24;
            for doc in &mut grid.docids {
                if *doc >= 1000 {
                    *doc += 1 << 24;
                }
            }
            grid.validate().unwrap();
            assert!(block_docid_width(None, grid.list(0).0) >= 24);
        }
        use crate::FamilyKind::{KMeans, LinRaw};
        let counts = crate::TermCounts::build(&grid);
        let global = crate::global_hist(&grid, &counts);
        let fits: Vec<_> = [
            (1, LinRaw, Scope::Global, None),
            (3, KMeans, Scope::PerTerm, Some(32)),
            (4, LinRaw, Scope::Global, None),
            (4, LinRaw, Scope::PerTerm, Some(32)),
            (8, KMeans, Scope::PerTerm, Some(u64::MAX)),
        ]
        .into_iter()
        .map(|(b, family, scope, pt_min_df)| {
            let config = QuantConfig {
                id: format!("{family:?}-{b}-{scope:?}"),
                family,
                b,
                q: None,
                p: (family == KMeans).then_some(2),
                scope,
                pt_min_df,
            };
            let (cbs, _) = crate::fit_config(&grid, &counts, &global, &config).unwrap();
            if pt_min_df == Some(u64::MAX) {
                assert!(cbs.local.is_empty());
            }
            (config, cbs)
        })
        .collect();
        for block in [64, 128, 256] {
            let docs = space::docid_space(&grid, block);
            let maxima = BlockMaxLevels::build(&grid, block);
            for (config, cbs) in &fits {
                let opts = Materialize::for_config(config, block as u16, 1234).unwrap();
                let model = opts.space(&grid, cbs, &docs, &maxima).unwrap();
                for packing in [Packing::Fixed, Packing::Adaptive] {
                    let (counter, counted) = opts
                        .write(&grid, cbs, packing, CountingSink::default())
                        .unwrap();
                    let path = dir.path().join(format!(
                        "{seed}-{block}-{}-{}",
                        config.id,
                        packing.suffix()
                    ));
                    let (_, written) = opts
                        .write(&grid, cbs, packing, FileSink::create(&path).unwrap())
                        .unwrap();
                    assert_eq!(counted, written);
                    assert_eq!(counter.file_len(), fs::metadata(&path).unwrap().len());
                    assert_eq!(counter.file_len(), counted.file_len());
                    check_space(written, &model, packing).unwrap();
                    let (index, ()) = verify_with(&path, false, |index| {
                        Ok((opts.round_trip_check(index, &grid, cbs)?, ()))
                    })
                    .unwrap();
                    assert!(!is_verified(&path).unwrap());
                    assert_eq!(index.component_bytes(1234), written);
                }
            }
        }
    }
}

#[test]
fn open_and_verify_reject_corruption() {
    let dir = TempDir::new("lsx-corrupt");
    let fixed = expected_toy(Packing::Fixed);
    let adaptive = expected_toy(Packing::Adaptive);
    let all = [
        ("last", 8448, vec![5], "last_docid"),
        (
            "understated_max",
            76,
            2.0f32.to_le_bytes().to_vec(),
            "max_value",
        ),
        ("offset", 8452, vec![1], "payload offset"),
        ("list_offset", 80, vec![255], "list offset"),
        ("df_exceeds_docs", 72, vec![103], "df exceeds num_docs"),
        ("reserved", 15, vec![1], "reserved"),
        ("reserved_tail", 60, vec![1], "reserved"),
        (
            "codebook_order",
            8356,
            0.5f32.to_le_bytes().to_vec(),
            "codebook",
        ),
        ("rank", 8341, vec![0], "rank"),
        ("section_pad", 8345, vec![1], "padding"),
        ("payload_pad", 8468, vec![0x84], "padding"),
    ];
    for (name, at, bytes, error) in all {
        corrupted(&dir, name, &fixed, at, &bytes, error);
    }
    // Adaptive term 512's single one-bit code switched to zero leaves its width nonminimal.
    corrupted(
        &dir,
        "nonminimal_adaptive",
        &adaptive,
        8495,
        &[0],
        "adaptive width",
    );
    corrupted(
        &dir,
        "code_past_prefix",
        &fixed,
        8482,
        &[1],
        "outside used codebook",
    );
}

fn corrupted(dir: &TempDir, name: &str, src: &[u8], at: usize, bytes: &[u8], error: &str) {
    let path = dir.path().join(name);
    let mut malformed = src.to_vec();
    malformed[at..at + bytes.len()].copy_from_slice(bytes);
    fs::write(&path, malformed).unwrap();
    for result in [LsxIndex::open(&path), verify(&path)] {
        let why = result.err().unwrap_or_else(|| panic!("{name} accepted"));
        assert!(format!("{why:#}").contains(error), "{name}: {why:#}");
    }
}

#[test]
fn deterministic_mutations_do_not_panic_in_open_or_verify() {
    let dir = TempDir::new("lsx-mutations");
    let path = dir.path().join("index");
    let layout = Layout {
        num_docs: 8,
        num_terms: 2,
        block: 2,
        bits: 2,
        packing: Packing::Adaptive,
        per_term_scope: true,
    };
    let rows = vec![vec![1.0, 2.0, 3.0, 0.0], vec![2.0, 4.0, 0.0, 0.0]];
    let mut writer =
        LsxWriter::new(FileSink::create(&path).unwrap(), layout, rows, vec![1], 0).unwrap();
    writer.write_term(&[0, 1, 6], &[0, 1, 1]).unwrap();
    writer.write_term(&[], &[]).unwrap();
    writer.finish().unwrap();
    assert!(LsxIndex::open(&path).is_ok());
    assert!(verify(&path).is_ok());
    let stamp = rinv::sidecar(&path, ".verified.json");
    fs::remove_file(&stamp).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    for byte in 0..bytes.len() {
        for bit in 0..8 {
            bytes[byte] ^= 1 << bit;
            fs::write(&path, &bytes).unwrap();
            let opened = LsxIndex::open(&path).is_ok();
            let verified = verify(&path).is_ok();
            assert_eq!(opened, verified, "flipped byte {byte}, bit {bit}");
            if verified {
                fs::remove_file(&stamp).unwrap();
            }
            bytes[byte] ^= 1 << bit;
        }
    }
    for len in 0..bytes.len() {
        fs::write(&path, &bytes[..len]).unwrap();
        assert!(LsxIndex::open(&path).is_err(), "truncated to {len} bytes");
        assert!(verify(&path).is_err(), "truncated to {len} bytes");
    }
}

#[test]
fn exact_open_requires_stamp_matching_metadata_and_all_pre_postings_bytes() {
    use std::fs::{File, FileTimes};
    use std::time::Duration;

    let dir = TempDir::new("lsx-stamp");
    let path = dir.path().join("index");
    let raw = expected_toy(Packing::Fixed);
    fs::write(&path, &raw).unwrap();
    assert!(LsxIndex::open_verified(&path).is_err());
    let base_hash = verify(&path).unwrap().header_lexicon_hash();
    assert!(LsxIndex::open_verified(&path).is_ok());

    let file = File::options().write(true).open(&path).unwrap();
    let mtime = file.metadata().unwrap().modified().unwrap();
    file.set_times(FileTimes::new().set_modified(mtime + Duration::from_secs(1)))
        .unwrap();
    assert!(!is_verified(&path).unwrap());
    assert!(LsxIndex::open_verified(&path).is_err());
    let mut changed = raw.clone();
    // The unused global 4.0 point becomes 5.0. Structure, scores, and the base hash still match.
    changed[8364..8368].copy_from_slice(&5.0f32.to_le_bytes());
    fs::write(&path, changed).unwrap();
    file.set_times(FileTimes::new().set_modified(mtime))
        .unwrap();
    assert!(!is_verified(&path).unwrap());
    assert!(LsxIndex::open_verified(&path).is_err());
    assert_eq!(
        LsxIndex::open(&path).unwrap().header_lexicon_hash(),
        base_hash
    );

    let mut changed = raw;
    changed[76..80].copy_from_slice(&2.0f32.to_le_bytes());
    fs::write(&path, changed).unwrap();
    file.set_times(FileTimes::new().set_modified(mtime))
        .unwrap();
    assert!(!is_verified(&path).unwrap());
    assert!(LsxIndex::open_verified(&path).is_err());
    assert!(LsxIndex::open(&path).is_err());
}

#[test]
fn old_unknown_and_extended_stamps_are_cache_misses() {
    let dir = TempDir::new("lsx-stamp-version");
    let path = dir.path().join("index");
    let stamp = rinv::sidecar(&path, ".verified.json");
    fs::write(&path, expected_toy(Packing::Fixed)).unwrap();
    drop(verify(&path).unwrap());
    let valid: serde_json::Value = serde_json::from_slice(&fs::read(&stamp).unwrap()).unwrap();
    for (field, value) in [
        ("version", None),
        ("version", Some(999)),
        ("extra", Some(1)),
    ] {
        let mut changed = valid.clone();
        let fields = changed.as_object_mut().unwrap();
        if let Some(value) = value {
            fields.insert(field.into(), serde_json::json!(value));
        } else {
            fields.remove(field);
        }
        fs::write(&stamp, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(!is_verified(&path).unwrap());
        assert!(LsxIndex::open_verified(&path).is_err());
        assert!(LsxIndex::open(&path).is_ok());
    }
}

#[test]
fn replacing_the_named_inode_during_verification_prevents_stamping() {
    use std::fs::{File, FileTimes};

    let dir = TempDir::new("lsx-stamp-replacement");
    let path = dir.path().join("index");
    let replacement = dir.path().join("replacement");
    let raw = expected_toy(Packing::Fixed);
    fs::write(&path, &raw).unwrap();
    fs::write(&replacement, raw).unwrap();
    let mtime = fs::metadata(&path).unwrap().modified().unwrap();
    File::options()
        .write(true)
        .open(&replacement)
        .unwrap()
        .set_times(FileTimes::new().set_modified(mtime))
        .unwrap();
    assert_eq!(
        fs::metadata(&replacement).unwrap().modified().unwrap(),
        mtime
    );

    let error = verify_with(&path, true, |_| {
        Ok((
            |block: DecodedBlock<'_>| {
                if block.term == 0 && block.start == 0 {
                    fs::rename(&replacement, &path)?;
                }
                Ok(())
            },
            (),
        ))
    })
    .err()
    .expect("changed inode accepted");
    assert!(format!("{error:#}").contains("file changed during verification"));
    assert!(!rinv::sidecar(&path, ".verified.json").exists());
}
