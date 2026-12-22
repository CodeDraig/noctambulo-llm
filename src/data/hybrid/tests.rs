use super::*;
use crate::data::LlmTokenizer;

#[test]
fn boundaries_preserve_original_bytes_and_overrides_win() {
    let mut lexicon = Lexicon::new();
    add_analyses(&mut lexicon, "carefully\tcare|ful|ly\nbusiness\tbusiness").unwrap();
    assert_eq!(
        pieces("ĠCarefully", &lexicon),
        (vec!["ĠCare", "ful", "ly"], false)
    );
    assert_eq!(pieces("BUSINESS", &lexicon), (vec!["BUSINESS"], true));
    assert_eq!(pieces("ĠUnknown", &lexicon), (vec!["ĠUnknown"], false));
    add_analyses(&mut lexicon, "carefully\tcarefully").unwrap();
    assert_eq!(pieces("carefully", &lexicon), (vec!["carefully"], true));
    for bad in [
        "cat",
        "dogs\tdog|",
        "smiled\tsmile|ed",
        "a\ta\na\ta",
        "bad\tb||ad",
        "A\tA",
    ] {
        assert!(add_analyses(&mut lexicon, bad).is_err(), "{bad:?}");
    }
}

#[test]
fn source_diversity_groups_books_by_author_or_genre() {
    let labels = ["a", "a", "b", "b"].map(String::from);
    assert!(Groups::new(&labels, 3).is_err());
    assert!(Groups::new(&[" ".into()], 1).is_err());
    let authors = [Groups::new(&labels, 4).unwrap()];
    assert_eq!(weight(&[(0, 100)], 4, &[]), 40);
    assert_eq!(weight(&[(0, 50), (1, 50)], 4, &authors), 60);
    assert_eq!(weight(&[(0, 50), (2, 50)], 4, &authors), 80);
    assert_eq!(
        weight(&[(0, 25), (1, 25), (2, 25), (3, 25)], 4, &authors),
        100
    );
}

#[test]
fn productivity_counts_types_and_preserves_whole_word_evidence() {
    let mut lexicon = Lexicon::new();
    add_analyses(
        &mut lexicon,
        "walking\twalk|ing\nwalked\twalk|ed\nmorning\tmorning",
    )
    .unwrap();
    let words = HashMap::from([
        ("Ġwalking".into(), vec![(0, 10)]),
        ("Ġwalked".into(), vec![(0, 5)]),
        ("Ġmorning".into(), vec![(0, 7)]),
    ]);
    let counts = training_counts(words, 1, &[], &lexicon);
    assert_eq!(counts["Ġwalk"], 16);
    assert_eq!(counts["ing"], 10);
    assert_eq!(counts["ed"], 5);
    assert_eq!(counts["Ġmorning"], 10);
    assert!(!counts.contains_key("Ġwalking"));
}

#[test]
fn hybrid_trains_an_ordinary_reversible_tokenizer() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("noctambulo_hybrid_{}", std::process::id()));
    fs::create_dir(&dir)?;
    let sources = [dir.join("one"), dir.join("two")];
    let output = dir.join("trained.json");
    let overrides = dir.join("overrides.tsv");
    fs::write(&overrides, "zogged\tzogg|ed\nzogging\tzogg|ing\n")?;
    for path in &sources {
        fs::write(path, "")?;
    }
    let run = |size, path: &Path| train(&sources, &[], &[], Some(&overrides), size, false, path);
    assert!(run(512, &output).is_err());
    fs::write(&sources[0], " zogged walked business\n".repeat(20))?;
    fs::write(&sources[1], " zogging walking business\n".repeat(20))?;
    assert!(run(257, &output).is_err());
    assert!(!output.exists());
    run(512, &output)?;
    let repeat = dir.join("repeat.json");
    run(512, &repeat)?;
    assert_eq!(fs::read(&output)?, fs::read(repeat)?);
    let tok = LlmTokenizer::from_file(output)?;
    for (input, stem, suffix) in [
        (" walking", "Ġwalk", "ing"),
        (" walked", "Ġwalk", "ed"),
        (" zogging", "Ġzogg", "ing"),
        (" zogged", "Ġzogg", "ed"),
    ] {
        assert_eq!(
            tok.inner().encode(input, true)?.get_tokens(),
            &[stem, suffix]
        );
    }
    let text = "  Aﬃx  Ｚ\tŵ e\u{301}\r\n🦉\0";
    let ids = tok.encode(text)?;
    assert_eq!(tok.decode(&ids)?, text);
    let mut stream = tok.decode_stream(true);
    let mut decoded = String::new();
    for id in ids {
        if let Some(chunk) = stream.step(id)? {
            decoded.push_str(&chunk);
        }
    }
    assert_eq!(decoded, text);
    Ok(())
}

#[test]
fn english_hybrid_matches_the_verb_audit() -> Result<()> {
    check_verb_audit(
        "english-hybrid",
        8192,
        7,
        [530, 1405, 121],
        [111, 577, 56],
        [467, 467, 296],
    )
}

#[test]
fn boundary_hybrid_matches_the_verb_audit() -> Result<()> {
    check_verb_audit(
        "english-hybrid-boundary",
        8192,
        10,
        [593, 1393, 70],
        [52, 687, 5],
        [655, 651, 418],
    )
}

#[test]
fn selective_matches_the_verb_audit() -> Result<()> {
    check_verb_audit(
        "english-hybrid-selective",
        16384,
        7,
        [576, 1428, 52],
        [1, 740, 3],
        [739, 734, 635],
    )
}

fn check_verb_audit(
    name: &str,
    size: usize,
    column: usize,
    expected: [usize; 3],
    expected_simple: [usize; 3],
    expected_alignment: [usize; 3],
) -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tokenizers")
        .join(name);
    let tok = LlmTokenizer::from_file(dir.join("custom_tokenizer.json"))?;
    assert_eq!(tok.vocab_size(), size);
    assert_eq!(tok.end_of_text_id(), Some(0));
    assert_eq!(tok.inner().token_to_id("<|padding|>"), Some(1));
    for symbol in ByteLevel::alphabet() {
        assert!(tok.inner().token_to_id(&symbol.to_string()).is_some());
    }
    let mut lemmas = HashSet::new();
    let mut totals = [0; 3];
    let mut simple = [0; 3];
    let mut alignment = [0; 3];
    let pairs = fs::read_to_string(dir.join("verb-pairs.csv"))?;
    for row in pairs.lines().skip(1) {
        // All fields in this fixed fixture are unquoted and comma-free.
        let cols = row.split(',').collect::<Vec<_>>();
        assert_eq!(cols.len(), column + 7);
        let lemma = cols[0];
        assert!(lemmas.insert(lemma));
        let mut lengths = [0; 2];
        for i in 0..2 {
            let text = format!(" {}", cols[i + 1]);
            let enc = tok.inner().encode(text.as_str(), true)?;
            assert_eq!(tok.decode(enc.get_ids())?, text);
            assert_eq!(
                enc.get_tokens().join("|").replace('Ġ', "␣"),
                cols[column + 1 + i],
                "{text}"
            );
            lengths[i] = enc.len();
        }
        let index = match lengths[0].cmp(&lengths[1]) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        };
        assert_eq!(cols[column], ["past", "equal", "ing"][index]);
        totals[index] += 1;
        if cols[1] == format!("{lemma}ed") && cols[2] == format!("{lemma}ing") {
            simple[index] += 1;
            if let (Some(past), Some(ing)) = (
                cols[column + 1].strip_suffix("|ed"),
                cols[column + 2].strip_suffix("|ing"),
            ) {
                alignment[0] += 1;
                if past == ing {
                    alignment[1] += 1;
                    alignment[2] += usize::from(past == format!("␣{lemma}"));
                }
            }
        }
    }
    assert_eq!(totals, expected);
    assert_eq!(simple, expected_simple);
    assert_eq!(alignment, expected_alignment);
    Ok(())
}

fn packaged(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tokenizers")
        .join(name)
        .join("custom_tokenizer.json")
}

#[test]
fn boundary_only_changes_the_pre_tokenizer_and_respects_every_cut() -> Result<()> {
    use tokenizers::Model;

    let base = packaged("english-hybrid");
    let boundary = packaged("english-hybrid-boundary");
    let mut old: serde_json::Value = serde_json::from_slice(&fs::read(base)?)?;
    let new: serde_json::Value = serde_json::from_slice(&fs::read(&boundary)?)?;
    assert_eq!(new["pre_tokenizer"]["type"], BOUNDARY_TYPE);
    assert_eq!(
        new["pre_tokenizer"]["boundaries"].as_array().unwrap().len(),
        10504
    );
    old["pre_tokenizer"] = new["pre_tokenizer"].clone();
    assert_eq!(old, new);

    let tok = LlmTokenizer::from_file(boundary)?;
    let model = tok.inner().get_model();
    // Compute the expected IDs from the original TSV, independently of
    // the serialized cuts. Whole-form exceptions still use ordinary BPE.
    for (word, parts) in ENGLISH.lines().filter_map(|line| line.split_once('\t')) {
        let mut expected = Vec::new();
        for piece in format!("Ġ{parts}").split('|') {
            expected.extend(model.tokenize(piece)?.into_iter().map(|t| t.id));
        }
        assert_eq!(tok.encode(&format!(" {word}"))?, expected, "{word}");
    }
    Ok(())
}

#[test]
fn boundaries_keep_case_offsets_and_unknown_spans_in_batches_and_streams() -> Result<()> {
    let tok = LlmTokenizer::from_file(packaged("english-hybrid-boundary"))?;
    let old = LlmTokenizer::from_file(packaged("english-hybrid"))?;
    let spans = tok.inner().encode(" climbed carefully", true)?;
    assert_eq!(spans.get_tokens(), &["Ġclimb", "ed", "Ġcare", "ful", "ly"]);
    assert_eq!(
        spans.get_offsets(),
        &[(1, 6), (6, 8), (9, 13), (13, 16), (16, 18)]
    );
    for input in [
        " borrowed morning business",
        " théclimbed",
        " xclimbed",
        "☃",
    ] {
        assert_eq!(tok.encode(input)?, old.encode(input)?);
    }
    let inputs = [
        "ClimBED",
        "  CAREFULLY!\t🦉\r\n",
        "ﬁ e\u{301} climbed.\0",
        "",
    ];
    let batch = tok.inner().encode_batch(inputs.to_vec(), true)?;
    for (text, encoded) in inputs.into_iter().zip(batch) {
        assert_eq!(round_trip(&tok, text)?, encoded.get_ids());
    }
    assert_eq!(
        tok.encode("ClimBED")?,
        [tok.encode("ClimB")?, tok.encode("ED")?].concat()
    );
    assert_eq!(tok.encode("<|endoftext|><|padding|>")?, [0, 1]);
    Ok(())
}

fn round_trip(tok: &LlmTokenizer, text: &str) -> Result<Vec<u32>> {
    let ids = tok.encode(text)?;
    assert!(
        tok.decode(&ids)? == text,
        "direct decoding changed the input"
    );
    let mut stream = tok.decode_stream(true);
    let mut decoded = String::new();
    for &id in &ids {
        if let Some(chunk) = stream.step(id)? {
            decoded.push_str(&chunk);
        }
    }
    assert!(decoded == text, "incremental decoding changed the input");
    Ok(ids)
}

#[test]
fn boundary_paragraphs_round_trip() -> Result<()> {
    check_paragraphs("english-hybrid-boundary", [4_211_149, 5_408_355])
}

#[test]
fn selective_paragraphs_round_trip() -> Result<()> {
    check_paragraphs("english-hybrid-selective", [3_963_927, 5_081_995])
}

fn check_paragraphs(name: &str, expected: [usize; 2]) -> Result<()> {
    let tok = LlmTokenizer::from_file(packaged(name))?;
    let dir = std::env::temp_dir().join(format!(
        "noctambulo_paragraphs_{name}_{}",
        std::process::id()
    ));
    fs::create_dir(&dir)?;
    let check = |path: &Path| -> Result<usize> {
        let text = fs::read_to_string(path)?;
        let direct = round_trip(&tok, &text)?;
        let bin = dir.join(path.file_name().unwrap()).with_extension("bin");
        crate::data::prepare_binary_dataset(path, &bin, &tok, None, false)?;
        let (ids, _) = tok.encode_file_streaming(bin, None)?;
        let eos = tok.end_of_text_id().unwrap();
        assert_eq!(ids.last(), Some(&eos));
        let mut paragraphs = text.lines();
        for doc in ids.split_inclusive(|&id| id == eos) {
            let line = paragraphs.next().unwrap();
            assert_eq!(tok.decode(doc)?, line);
            assert_eq!(&doc[..doc.len() - 1], tok.encode(line)?);
        }
        assert_eq!(paragraphs.next(), None);
        assert_eq!(ids.len(), direct.len());
        Ok(ids.len())
    };
    let sample = dir.join("sample.txt");
    fs::write(&sample, "They climbed carefully.\nA smiling 🦉\n")?;
    check(&sample)?;

    // Optional original downloads and hash-checked texts from tools/hybrid/books.py.
    if let Some(root) = std::env::var_os("NOCTAMBULO_BOUNDARY_BOOKS").map(PathBuf::from) {
        let mut totals = [0; 2];
        for id in [
            17192, 2148, 1952, 46, 43, 11, 1524, 64317, 84, 1661, 1342, 98, 2701, 135, 2600, 10,
        ] {
            let name = format!("{id}.txt");
            let selected = check(&root.join("text").join(&name))?;
            let raw = fs::read_to_string(root.join("raw").join(&name))?;
            let original = round_trip(&tok, &raw)?.len();
            println!("Gutenberg {id} selected={selected} raw={original}");
            totals[0] += selected;
            totals[1] += original;
        }
        assert_eq!(totals, expected);
    }
    Ok(())
}

#[test]
fn boundary_binaries_are_distinct_from_the_same_hybrid_vocabulary() -> Result<()> {
    use crate::data::{save_tokens_to_binary, tokenizer_vocab_hash};

    let old = LlmTokenizer::from_file(packaged("english-hybrid"))?;
    let new = LlmTokenizer::from_file(packaged("english-hybrid-boundary"))?;
    assert_eq!(tokenizer_vocab_hash(&old), 0x1f96_d211_9e9f_a679);
    assert_ne!(tokenizer_vocab_hash(&old), tokenizer_vocab_hash(&new));
    let dir = std::env::temp_dir().join(format!("noctambulo_boundary_{}", std::process::id()));
    fs::create_dir(&dir)?;
    for (encoder, other) in [(&old, &new), (&new, &old)] {
        let hash = tokenizer_vocab_hash(encoder);
        let path = dir.join(format!("{hash:x}.bin"));
        let ids = encoder.encode(" climbed carefully")?;
        save_tokens_to_binary(&path, &ids, 8192, hash)?;
        assert_eq!(encoder.encode_file_streaming(&path, None)?.0, ids);
        let err = other.encode_file_streaming(&path, None).unwrap_err();
        assert!(err.to_string().contains("Tokenizer/dataset mismatch"));
    }
    Ok(())
}

#[test]
fn embedded_boundaries_reject_invalid_or_conflicting_spellings() {
    for bad in [
        vec!["walk|"],
        vec!["wal|k", "wa|lk"],
        vec!["é|d"],
        vec!["no_cut"],
    ] {
        let pre = serde_json::json!({"type": BOUNDARY_TYPE, "boundaries": bad});
        assert!(serde_json::from_value::<RuntimePreTokenizer>(pre).is_err());
    }
}
