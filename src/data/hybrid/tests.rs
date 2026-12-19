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
    let run = |size, path: &Path| train(&sources, &[], &[], Some(&overrides), size, path);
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
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tokenizers/english-hybrid");
    let tok = LlmTokenizer::from_file(dir.join("custom_tokenizer.json"))?;
    assert_eq!(tok.vocab_size(), 8192);
    assert_eq!(tok.end_of_text_id(), Some(0));
    assert_eq!(tok.inner().token_to_id("<|padding|>"), Some(1));
    for symbol in ByteLevel::alphabet() {
        assert!(tok.inner().token_to_id(&symbol.to_string()).is_some());
    }
    let mut lemmas = HashSet::new();
    let mut totals = [0; 3];
    let mut simple = [0; 3];
    let mut aligned = 0;
    let pairs = fs::read_to_string(dir.join("verb-pairs.csv"))?;
    for row in pairs.lines().skip(1) {
        // All fields in this fixed fixture are unquoted and comma-free.
        let cols = row.split(',').collect::<Vec<_>>();
        assert_eq!(cols.len(), 14);
        let lemma = cols[0];
        assert!(lemmas.insert(lemma));
        let mut lengths = [0; 2];
        for i in 0..2 {
            let text = format!(" {}", cols[i + 1]);
            let enc = tok.inner().encode(text.as_str(), true)?;
            assert_eq!(tok.decode(enc.get_ids())?, text);
            assert_eq!(
                enc.get_tokens().join("|").replace('Ġ', "␣"),
                cols[i + 8],
                "{text}"
            );
            lengths[i] = enc.len();
        }
        let index = match lengths[0].cmp(&lengths[1]) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        };
        assert_eq!(cols[7], ["past", "equal", "ing"][index]);
        totals[index] += 1;
        if cols[1] == format!("{lemma}ed") && cols[2] == format!("{lemma}ing") {
            simple[index] += 1;
            if cols[8] == format!("␣{lemma}|ed") && cols[9] == format!("␣{lemma}|ing") {
                aligned += 1;
            }
        }
    }
    assert_eq!(totals, [530, 1405, 121]);
    assert_eq!(simple, [111, 577, 56]);
    assert_eq!(aligned, 296);
    Ok(())
}
