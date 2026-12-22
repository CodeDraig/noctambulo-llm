//! Continue the frequency-resolved Boundary 8K vocabulary. Evidence changes
//! the ranking of legal BPE merges only. The encoder stays Boundary V1.
use super::{
    Groups, Lexicon, Occurrences, RuntimePreTokenizer, add_analyses, byte_tokenizer, byte_trainer,
    pieces, read_sources, weight,
};
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::{AddedToken, Model, Result};

const BASE: usize = 8192;
pub const SIZE: usize = 16384;
// Each occurrence already contributes one vote per unit of source weight.
// Reward exact completions without banning frequent intermediate merges.
const WORD_BONUS: u64 = 3;
const PART_BONUS: u64 = 5;
const MERGES: &str = include_str!("../../../tokenizers/english-hybrid-selective/base-merges.tsv");
const FORMS: &str =
    include_str!("../../../tokenizers/english-hybrid/morphology-gutenberg-frequency.tsv");

type Pair = (u32, u32);

struct Inventory {
    tokens: Vec<String>,
    vocab: Vocab,
    merges: Vec<(String, String)>,
}

impl Inventory {
    fn seed() -> Result<(Self, Vec<AddedToken>)> {
        // Use the same ordered special tokens and byte alphabet as ordinary BPE.
        let mut bytes = BPE::default();
        let special = byte_trainer(258)?.do_train(&Default::default(), &mut bytes)?;
        let mut seed = Self {
            tokens: (0..258).map(|i| bytes.id_to_token(i).unwrap()).collect(),
            vocab: bytes.get_vocab().into_iter().collect(),
            merges: Vec::with_capacity(SIZE - 258),
        };
        for row in MERGES.lines() {
            let (left, right) = row.split_once('\t').ok_or("Invalid base merge")?;
            seed.append((left.parse()?, right.parse()?))?;
        }
        if seed.tokens.len() != BASE {
            return Err("Expected exactly 8192 frozen entries".into());
        }
        Ok((seed, special))
    }

    fn append(&mut self, (left, right): Pair) -> Result<u32> {
        let a = self.tokens.get(left as usize).ok_or("Bad left merge ID")?;
        let b = self
            .tokens
            .get(right as usize)
            .ok_or("Bad right merge ID")?;
        let token = format!("{a}{b}");
        let id = self.tokens.len() as u32;
        if self.vocab.contains_key(&token) {
            return Err(format!("Duplicate merge for {token}").into());
        }
        self.merges.push((a.clone(), b.clone()));
        self.vocab.insert(token.clone(), id);
        self.tokens.push(token);
        Ok(id)
    }

    fn model(&self) -> Result<BPE> {
        BPE::builder()
            .vocab_and_merges(self.vocab.clone(), self.merges.clone())
            .build()
    }
}

#[derive(Default)]
struct Compounds(HashMap<String, HashSet<usize>>);

impl Compounds {
    fn observe(&mut self, line: &str) {
        if !line.contains('-') {
            return;
        }
        for s in line.split(|c: char| c != '-' && !c.is_alphabetic()) {
            if let Some((a, b)) = s.split_once('-')
                && a.len().min(b.len()) >= 2
                && !b.contains('-')
                && s.is_ascii()
            {
                self.0
                    .entry(format!("{a}{b}").to_ascii_lowercase())
                    .or_default()
                    .insert(a.len());
            }
        }
    }

    fn cut(&self, word: &str, attested: &HashSet<String>) -> Option<usize> {
        let cuts = self.0.get(word)?;
        if cuts.len() != 1 {
            return None;
        }
        let i = *cuts.iter().next()?;
        (attested.contains(&word[..i]) && attested.contains(&word[i..])).then_some(i)
    }
}

struct Span {
    ids: Vec<u32>,
    weight: u64,
    // Extra votes only on the merge completing this exact span.
    bonus: u64,
    // Optional split in the encoded spelling, including the leading Ġ.
    compound: Option<usize>,
}

fn spans(
    words: HashMap<String, Occurrences>,
    documents: usize,
    groups: &[Groups<'_>],
    lexicon: &Lexicon,
    compounds: &Compounds,
    model: &BPE,
) -> Result<Vec<Span>> {
    let mut attested = HashSet::new();
    let mut families = HashMap::<String, HashSet<String>>::new();
    for (span, counts) in &words {
        let word = span.trim_start_matches('Ġ').to_ascii_lowercase();
        if !word.is_empty() && word.bytes().all(|b| b.is_ascii_lowercase()) {
            if counts.len() >= 2 {
                attested.insert(word.clone());
            }
            let (parts, _) = pieces(&word, lexicon);
            if parts.len() > 1 {
                for part in parts {
                    families
                        .entry(part.to_owned())
                        .or_default()
                        .insert(word.clone());
                }
            }
        }
    }
    let mut spans = Vec::new();
    for (span, counts) in words {
        let weight = weight(&counts, documents, groups);
        let (parts, _) = pieces(&span, lexicon);
        for &part in &parts {
            let ids: Vec<_> = model.tokenize(part)?.into_iter().map(|t| t.id).collect();
            if ids.len() < 2 {
                continue;
            }
            let bare = part.strip_prefix('Ġ').unwrap_or(part);
            let word = bare.to_ascii_lowercase();
            let mut compound = None;
            let bonus = if parts.len() > 1 {
                // Count distinct spellings, never recasings or repeated occurrences.
                if families.get(&word).is_some_and(|f| f.len() >= 2) {
                    PART_BONUS
                } else {
                    0
                }
            } else {
                if !lexicon.contains_key(&word) {
                    compound = compounds
                        .cut(&word, &attested)
                        .map(|i| i + part.len() - bare.len());
                }
                if attested.contains(&word) {
                    WORD_BONUS
                } else {
                    0
                }
            };
            spans.push(Span {
                ids,
                weight,
                bonus,
                compound,
            });
        }
    }
    Ok(spans)
}

#[derive(Default)]
struct Candidate {
    frequency: u64,
    score: u64,
    spans: BTreeSet<usize>,
}

#[derive(Default)]
struct Ranking {
    pairs: HashMap<Pair, Candidate>,
    // Prefer the lower pair of IDs on exact ties, regardless of hash order.
    order: BTreeSet<(Reverse<u64>, Pair)>,
}

impl Ranking {
    // Recompute *all* neighbours in each changed span. When a span shrinks
    // to two IDs its final pair earns a bonus even if it existed elsewhere.
    fn update(&mut self, index: usize, span: &Span, tokens: &[String], add: bool) {
        let mut start = 0;
        for (i, ids) in span.ids.windows(2).enumerate() {
            let pair = (ids[0], ids[1]);
            let middle = start + tokens[pair.0 as usize].len();
            let end = middle + tokens[pair.1 as usize].len();
            let bonus = if span.ids.len() == 2 {
                span.bonus
            } else if span.compound.is_some_and(|cut| {
                (start == 0 && end == cut) || (start == cut && i + 2 == span.ids.len())
            }) {
                PART_BONUS
            } else {
                0
            };
            start = middle;
            let points = span.weight * (1 + bonus);
            let entry = self.pairs.entry(pair).or_default();
            if entry.frequency >= 2 {
                self.order.remove(&(Reverse(entry.score), pair));
            }
            if add {
                entry.frequency += span.weight;
                entry.score += points;
                entry.spans.insert(index);
            } else {
                entry.frequency -= span.weight;
                entry.score -= points;
                entry.spans.remove(&index);
            }
            if entry.frequency >= 2 {
                self.order.insert((Reverse(entry.score), pair));
            }
        }
    }

    fn extend(&mut self, inventory: &mut Inventory, spans: &mut [Span], size: usize) -> Result<()> {
        for (index, span) in spans.iter().enumerate() {
            self.update(index, span, &inventory.tokens, true);
        }
        while inventory.tokens.len() < size {
            let Some(&(_, pair)) = self.order.first() else {
                return Err(format!(
                    "Insufficient repeated pairs to reach {size} entries. Supply more text."
                )
                .into());
            };
            let id = inventory.append(pair)?;
            let affected = std::mem::take(&mut self.pairs.get_mut(&pair).unwrap().spans);
            for index in affected {
                let span = &mut spans[index];
                self.update(index, span, &inventory.tokens, false);
                let mut next = Vec::with_capacity(span.ids.len());
                for &t in &span.ids {
                    if t == pair.1 && next.last() == Some(&pair.0) {
                        *next.last_mut().unwrap() = id;
                    } else {
                        next.push(t);
                    }
                }
                span.ids = next;
                self.update(index, span, &inventory.tokens, true);
            }
        }
        Ok(())
    }
}

pub fn train(
    sources: &[PathBuf],
    authors: &[String],
    genres: &[String],
    output: &Path,
) -> Result<()> {
    let groups = [authors, genres]
        .into_iter()
        .filter(|g| !g.is_empty())
        .map(|g| Groups::new(g, sources.len()))
        .collect::<Result<Vec<_>>>()?;
    let mut lexicon = Lexicon::new();
    add_analyses(&mut lexicon, FORMS)?;
    let (mut inventory, special) = Inventory::seed()?;
    let mut compounds = Compounds::default();
    let words = read_sources(sources, |line| compounds.observe(line))?;
    let mut spans = spans(
        words,
        sources.len(),
        &groups,
        &lexicon,
        &compounds,
        &inventory.model()?,
    )?;
    println!(
        "Extending {BASE} fixed entries on {} sources and {} unmerged spans",
        sources.len(),
        spans.len()
    );
    Ranking::default().extend(&mut inventory, &mut spans, SIZE)?;
    let pre = RuntimePreTokenizer::NoctambuloBoundaryV1 {
        boundaries: lexicon,
    };
    let mut tokenizer = byte_tokenizer(inventory.model()?, pre)?;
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
mod tests {
    use super::*;

    #[test]
    fn packaged_prefix_and_merge_ranks_are_frozen() -> Result<()> {
        let (seed, _) = Inventory::seed()?;
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tokenizers/english-hybrid-selective/custom_tokenizer.json");
        let tok = crate::data::LlmTokenizer::from_file(&path)?;
        assert_eq!(crate::data::tokenizer_vocab_hash(&tok), 0xfd499564a20089cf);
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let model = &json["model"];
        for (i, token) in seed.tokens.iter().enumerate() {
            assert_eq!(model["vocab"][token], i);
        }
        let merges = model["merges"].as_array().unwrap();
        assert_eq!(merges.len(), SIZE - 258);
        assert_eq!(
            serde_json::to_value(seed.merges)?,
            serde_json::to_value(&merges[..BASE - 258])?
        );
        for (i, pair) in merges.iter().enumerate() {
            let left = pair[0].as_str().unwrap();
            let right = pair[1].as_str().unwrap();
            let id = i + 258;
            assert_eq!(model["vocab"][format!("{left}{right}")], id);
            for part in [left, right] {
                assert!(model["vocab"][part].as_u64().unwrap() < id as u64);
            }
        }
        let mut boundaries = Lexicon::new();
        add_analyses(&mut boundaries, FORMS)?;
        let rules = RuntimePreTokenizer::NoctambuloBoundaryV1 { boundaries };
        assert_eq!(json["pre_tokenizer"], serde_json::to_value(rules)?);
        Ok(())
    }

    #[test]
    fn bonuses_apply_only_to_attested_completions() -> Result<()> {
        let mut lexicon = Lexicon::new();
        add_analyses(&mut lexicon, "walked\twalk|ed\nwalking\twalk|ing\n")?;
        let mut compounds = Compounds::default();
        compounds.observe("Sun-light, ink-well, and fo-obar foo-bar.");
        let mut words = HashMap::new();
        for w in [
            "Ġsunlight",
            "sun",
            "light",
            "Ġwalking",
            "Walked",
            "day",
            "inkwell",
        ] {
            words.insert(w.to_owned(), vec![(0, 4), (1, 2)]);
        }
        words.insert("daylight".into(), vec![(0, 17)]);
        let mut model = BPE::default();
        byte_trainer(258)?.do_train(&Default::default(), &mut model)?;
        let mut scored = HashMap::new();
        for s in spans(words, 2, &[], &lexicon, &compounds, &model)? {
            let name: String = s
                .ids
                .iter()
                .map(|&i| model.id_to_token(i).unwrap())
                .collect();
            scored.insert(name, (s.bonus, s.compound));
        }
        assert_eq!(scored["Ġsunlight"], (3, Some("Ġsun".len())));
        assert_eq!(scored["inkwell"], (3, None));
        assert_eq!(scored["daylight"], (0, None));
        assert_eq!(scored["Ġwalk"], (5, None));
        assert_eq!(scored["Walk"], (5, None));
        assert_eq!(scored["ing"], (0, None));
        assert_eq!(
            compounds.cut("foobar", &["foo".into(), "bar".into()].into()),
            None
        );
        Ok(())
    }

    #[test]
    fn ranking_rewards_units_and_keeps_high_frequency_fragments() -> Result<()> {
        let mut inv = Inventory {
            tokens: "abcdef".chars().map(|c| c.to_string()).collect(),
            vocab: "abcdef"
                .chars()
                .enumerate()
                .map(|(i, c)| (c.to_string(), i as u32))
                .collect(),
            merges: vec![],
        };
        let mut spans = [
            Span {
                ids: vec![0, 1, 2],
                weight: 3,
                bonus: 3,
                compound: Some(2),
            },
            Span {
                ids: vec![3, 4],
                weight: 4,
                bonus: 3,
                compound: None,
            },
            Span {
                ids: vec![5, 5, 5, 5],
                weight: 7,
                bonus: 0,
                compound: None,
            },
        ];
        let mut rank = Ranking::default();
        // ff (21) wins first, followed by ab (18), de (16), abc (12), ffff (7).
        rank.extend(&mut inv, &mut spans, 11)?;
        assert_eq!(&inv.tokens[6..], ["ff", "ab", "de", "abc", "ffff"]);
        assert!(rank.order.is_empty());
        assert_eq!(spans[2].ids, [10]);
        assert!(Ranking::default().extend(&mut inv, &mut spans, 12).is_err());
        Ok(())
    }
}
