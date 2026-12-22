//! The original hybrids share a merge trainer. Selective continues a
//! frozen boundary model with evidence-weighted merges.
mod boundary;
pub mod selective;
use super::tokenizer::{byte_tokenizer, byte_trainer};
pub(crate) use boundary::{BOUNDARY_TYPE, RuntimePreTokenizer};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Result};

const ENGLISH: &str = include_str!("../../tokenizers/english-hybrid/morphology.tsv");
// Each entry stores byte offsets in the original ASCII spelling. An entry
// with no cuts explicitly favors the whole word over a misleading analysis.
type Lexicon = HashMap<String, Vec<usize>>;
type Occurrences = Vec<(usize, u64)>; // (source index, occurrences in source)

// Only literal ASCII spellings admit byte cuts. Never accept an offset
// from a file directly, particularly one that could split a UTF-8 sequence.
fn parse_form(parts: &str) -> Option<(String, Vec<usize>)> {
    let mut spelling = String::with_capacity(parts.len());
    let mut cuts = Vec::new();
    for part in parts.split('|') {
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_lowercase()) {
            return None;
        }
        if !spelling.is_empty() {
            cuts.push(spelling.len());
        }
        spelling.push_str(part);
    }
    Some((spelling, cuts))
}

fn add_analyses(lexicon: &mut Lexicon, data: &str) -> Result<()> {
    let mut seen = HashSet::new();
    for (line, row) in data.lines().enumerate() {
        if row.is_empty() || row.starts_with('#') {
            continue;
        }
        let (word, parts) = row.split_once('\t').unwrap_or_default();
        if let Some((spelling, cuts)) = parse_form(parts)
            && spelling == word
            && seen.insert(word)
        {
            lexicon.insert(spelling, cuts);
        } else {
            return Err(format!(
                "Invalid or duplicate morphology on line {}: {row}",
                line + 1
            )
            .into());
        }
    }
    Ok(())
}

fn read_sources(
    paths: &[PathBuf],
    mut observe: impl FnMut(&str),
) -> Result<HashMap<String, Occurrences>> {
    let bytes = ByteLevel::default().add_prefix_space(false);
    let mut words = HashMap::<String, Occurrences>::new();
    for (index, path) in paths.iter().enumerate() {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut reader = BufReader::new(file);
        let mut line = String::new();
        while reader.read_line(&mut line)? != 0 {
            observe(&line);
            // Keep the line ending, just as Tokenizer::train_from_files does.
            let mut text = PreTokenizedString::from(line.as_str());
            bytes.pre_tokenize(&mut text)?;
            for (span, _, _) in text.get_splits(OffsetReferential::Original, OffsetType::Byte) {
                let counts = words.entry(span.to_owned()).or_default();
                if let Some((last, n)) = counts.last_mut()
                    && *last == index
                {
                    *n += 1;
                } else {
                    counts.push((index, 1));
                }
            }
            line.clear();
        }
    }
    Ok(words)
}

struct Groups<'a> {
    labels: &'a [String],
    distinct: usize,
}

impl<'a> Groups<'a> {
    fn new(labels: &'a [String], sources: usize) -> Result<Self> {
        if labels.len() != sources || labels.iter().any(|s| s.trim().is_empty()) {
            return Err(format!("Expected {sources} nonempty labels, one per source").into());
        }
        let distinct = labels
            .iter()
            .map(|s| s.trim())
            .collect::<HashSet<_>>()
            .len();
        Ok(Self { labels, distinct })
    }
}

// Effective number of sources (inverse Simpson concentration), normalized
// by the available sources. A single prolific author counts as one author.
fn weight(counts: &[(usize, u64)], documents: usize, groups: &[Groups<'_>]) -> u64 {
    let total = counts.iter().map(|&(_, n)| n).sum::<u64>() as f64;
    let spread = |squares: f64, n: usize| total * total / (squares * n as f64);
    let mut support = spread(
        counts.iter().map(|&(_, n)| (n as f64).powi(2)).sum(),
        documents,
    );
    for group in groups {
        let mut by_label = BTreeMap::new();
        for &(doc, n) in counts {
            *by_label.entry(group.labels[doc].trim()).or_insert(0_u64) += n;
        }
        support += spread(
            by_label.values().map(|&n| (n as f64).powi(2)).sum(),
            group.distinct,
        );
    }
    let diversity = support / (1 + groups.len()) as f64;
    (total * (0.2 + 0.8 * diversity)).round().max(1.0) as u64
}

fn pieces<'a>(span: &'a str, lexicon: &Lexicon) -> (Vec<&'a str>, bool) {
    // ByteLevel renders an actual leading space as Ġ. Leave it on the stem
    // or prefix and keep the original case. No byte escapes are rewritten.
    let word = span.strip_prefix('Ġ').unwrap_or(span);
    let Some(cuts) = lexicon.get(&word.to_ascii_lowercase()) else {
        return (vec![span], false);
    };
    let prefix = span.len() - word.len();
    let mut parts = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for &pos in cuts {
        parts.push(&span[start..prefix + pos]);
        start = prefix + pos;
    }
    parts.push(&span[start..]);
    (parts, cuts.is_empty())
}

fn training_counts(
    words: HashMap<String, Occurrences>,
    documents: usize,
    groups: &[Groups<'_>],
    lexicon: &Lexicon,
) -> HashMap<String, u64> {
    let mut counts = HashMap::<String, u64>::new();
    for (span, hits) in words {
        let score = weight(&hits, documents, groups);
        let (parts, protected) = pieces(&span, lexicon);
        for (i, &part) in parts.iter().enumerate() {
            let n = counts.entry(part.to_owned()).or_default();
            // One additional vote per additional distinct surface type.
            if *n != 0 && !parts[..i].contains(&part) {
                *n += 1;
            }
            *n += score;
            if protected {
                *n += score / 2;
            }
        }
    }
    counts
}

pub fn train(
    sources: &[PathBuf],
    authors: &[String],
    genres: &[String],
    overrides: Option<&Path>,
    vocab_size: usize,
    enforce_boundaries: bool,
    output: &Path,
) -> Result<()> {
    let trainer = byte_trainer(vocab_size)?;
    let groups = [authors, genres]
        .into_iter()
        .filter(|labels| !labels.is_empty())
        .map(|labels| Groups::new(labels, sources.len()))
        .collect::<Result<Vec<_>>>()?;
    let mut lexicon = Lexicon::new();
    add_analyses(&mut lexicon, ENGLISH)?;
    if let Some(path) = overrides {
        add_analyses(&mut lexicon, &fs::read_to_string(path)?)?;
    }
    let words = read_sources(sources, |_| {})?;
    if words.is_empty() {
        return Err("Hybrid tokenizer training requires nonempty text".into());
    }
    println!(
        "Hybrid training on {} sources, {} distinct byte-level spans",
        sources.len(),
        words.len()
    );
    let counts = training_counts(words, sources.len(), &groups, &lexicon);
    let mut model = BPE::default();
    let special = trainer.do_train(
        &counts.into_iter().map(|(s, n)| (s.into(), n)).collect(),
        &mut model,
    )?;
    // Choose the encoding policy only after all merges and IDs are fixed.
    let pre = if enforce_boundaries {
        RuntimePreTokenizer::NoctambuloBoundaryV1 {
            boundaries: lexicon,
        }
    } else {
        RuntimePreTokenizer::Standard(ByteLevel::default().add_prefix_space(false).into())
    };
    let mut tokenizer = byte_tokenizer(model, pre)?;
    tokenizer.add_special_tokens(special)?;
    tokenizer.save(output, true)?;
    println!(
        "Trained {} entries in {}",
        tokenizer.get_vocab_size(true),
        output.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests;
