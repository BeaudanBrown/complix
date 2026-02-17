// .cplx file scanning, info-string parsing, and chunk extraction

use crate::errors::ComplixError;
use crate::types::{Chunk, ChunkConfig, ChunkKind};
use regex::Regex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

/// Intermediate representation of parsed info-string attributes.
#[derive(Debug)]
struct ParsedAttributes {
    id: String,
    kind: ChunkKind,
    target: Option<PathBuf>,
    model: Option<String>,
    temperature: Option<f32>,
}

// ---------------------------------------------------------------------------
// 2.1 — Recursive file scanning
// ---------------------------------------------------------------------------

/// Recursively scan a directory for `*.cplx` files and return them in sorted
/// (deterministic) order.
pub fn scan_spec_files(dir: &Path) -> Result<Vec<PathBuf>, ComplixError> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in WalkDir::new(dir).sort_by_file_name().into_iter() {
        let entry = entry.map_err(|e| ComplixError::IoError(e.into()))?;
        let path = entry.path();
        if path.is_file() {
            if let Some(ext) = path.extension() {
                if ext == "cplx" {
                    paths.push(path.to_path_buf());
                }
            }
        }
    }
    Ok(paths)
}

// ---------------------------------------------------------------------------
// 2.2 — Info string parsing
// ---------------------------------------------------------------------------

/// Tokenize a cplx info string into key=value pairs, respecting double-quoted
/// values. The leading `cplx` tag is expected to already be confirmed by the
/// caller; this function receives the full info string and skips the first token.
///
/// Examples:
///   `cplx id=foo kind=literal`
///   `cplx id=bar kind=prompt target="src/my module/file.rs" model=gpt-4o temp=0.5`
fn parse_info_string(info: &str, file: &Path) -> Result<ParsedAttributes, ComplixError> {
    let make_err = |msg: String| ComplixError::ParseError {
        file: file.to_path_buf(),
        message: msg,
    };

    // Tokenize: split on whitespace but respect double-quoted values in key=value pairs.
    let tokens = tokenize_info_string(info);

    // Skip the leading "cplx" tag.
    let kv_tokens = if let Some(first) = tokens.first() {
        if first == "cplx" {
            &tokens[1..]
        } else {
            &tokens[..]
        }
    } else {
        return Err(make_err("empty info string".to_string()));
    };

    // Parse key=value pairs into a map.
    let mut attrs: HashMap<String, String> = HashMap::new();
    for token in kv_tokens {
        if let Some(eq_pos) = token.find('=') {
            let key = &token[..eq_pos];
            let value = &token[eq_pos + 1..];
            // Strip surrounding double quotes if present.
            let value = if value.starts_with('"') && value.ends_with('"') && value.len() >= 2 {
                &value[1..value.len() - 1]
            } else {
                value
            };
            attrs.insert(key.to_string(), value.to_string());
        } else {
            return Err(make_err(format!(
                "expected key=value pair, got '{token}'"
            )));
        }
    }

    // Extract required: id
    let id = attrs
        .get("id")
        .ok_or_else(|| {
            ComplixError::MissingAttribute {
                chunk_id: "<unknown>".to_string(),
                attribute: "id".to_string(),
            }
        })?
        .clone();

    // Extract required: kind
    let kind_str = attrs.get("kind").ok_or_else(|| {
        ComplixError::MissingAttribute {
            chunk_id: id.clone(),
            attribute: "kind".to_string(),
        }
    })?;
    let kind = match kind_str.as_str() {
        "literal" => ChunkKind::Literal,
        "prompt" => ChunkKind::Prompt,
        other => {
            return Err(make_err(format!(
                "chunk '{id}': kind must be 'literal' or 'prompt', got '{other}'"
            )));
        }
    };

    // Extract optional: target
    let target = attrs.get("target").map(|t| PathBuf::from(t));

    // Extract optional: model
    let model = attrs.get("model").cloned();

    // Extract optional: temp
    let temperature = attrs
        .get("temp")
        .map(|t| {
            t.parse::<f32>().map_err(|_| {
                make_err(format!("chunk '{id}': invalid temperature value '{t}'"))
            })
        })
        .transpose()?;

    Ok(ParsedAttributes {
        id,
        kind,
        target,
        model,
        temperature,
    })
}

/// Tokenize an info string into logical tokens, keeping `key="quoted value"`
/// together as a single token.
fn tokenize_info_string(info: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;

    for ch in info.chars() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                current.push(ch);
            }
            ' ' | '\t' if !in_quotes => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            _ => {
                current.push(ch);
            }
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

// ---------------------------------------------------------------------------
// 2.3 — Single-file chunk extraction
// ---------------------------------------------------------------------------

/// Parse a single `.cplx` file and extract all chunks defined within it.
///
/// Uses `pulldown-cmark` to find fenced code blocks whose info string starts
/// with `cplx`, then parses the info string and content to produce `Chunk`
/// values.
pub fn parse_cplx_file(path: &Path) -> Result<Vec<Chunk>, ComplixError> {
    use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

    let source = std::fs::read_to_string(path)?;
    let parser = Parser::new_ext(&source, Options::all());

    let dep_re = Regex::new(r"\{\{chunk:([a-zA-Z0-9_.:-]+)\}\}")
        .expect("dependency regex is valid");

    let mut chunks = Vec::new();
    let mut in_cplx_block = false;
    let mut current_attrs: Option<ParsedAttributes> = None;
    let mut content_buf = String::new();

    for event in parser {
        match event {
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(ref info))) => {
                let info_str = info.trim();
                if info_str.starts_with("cplx") {
                    match parse_info_string(info_str, path) {
                        Ok(attrs) => {
                            in_cplx_block = true;
                            current_attrs = Some(attrs);
                            content_buf.clear();
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            Event::Text(ref text) if in_cplx_block => {
                content_buf.push_str(text);
            }
            Event::End(TagEnd::CodeBlock) if in_cplx_block => {
                if let Some(attrs) = current_attrs.take() {
                    // Extract dependencies from template content.
                    let dependencies: Vec<String> = dep_re
                        .captures_iter(&content_buf)
                        .map(|cap| cap[1].to_string())
                        .collect();

                    chunks.push(Chunk {
                        id: attrs.id,
                        kind: attrs.kind,
                        target: attrs.target,
                        raw_template: content_buf.clone(),
                        config: ChunkConfig {
                            model: attrs.model,
                            temperature: attrs.temperature,
                        },
                        dependencies,
                    });
                }
                in_cplx_block = false;
                content_buf.clear();
            }
            _ => {}
        }
    }

    Ok(chunks)
}

// ---------------------------------------------------------------------------
// 2.4 — Aggregate parser with duplicate detection
// ---------------------------------------------------------------------------

/// Scan all `.cplx` files under `dir`, parse them, and return all chunks.
/// Fails fast with `DuplicateChunkId` if any chunk ID appears in more than
/// one file.
pub fn parse_all_specs(dir: &Path) -> Result<Vec<Chunk>, ComplixError> {
    let files = scan_spec_files(dir)?;
    let mut all_chunks = Vec::new();
    // Track which file each chunk ID came from for duplicate detection.
    let mut id_sources: HashMap<String, String> = HashMap::new();

    for file in &files {
        let chunks = parse_cplx_file(file)?;
        for chunk in chunks {
            let file_str = file.display().to_string();
            if let Some(prev_file) = id_sources.get(&chunk.id) {
                return Err(ComplixError::DuplicateChunkId {
                    id: chunk.id.clone(),
                    file1: prev_file.clone(),
                    file2: file_str,
                });
            }
            id_sources.insert(chunk.id.clone(), file_str);
            all_chunks.push(chunk);
        }
    }

    Ok(all_chunks)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    /// Helper: create a temp dir with the given .cplx files and return the dir path.
    fn make_temp_specs(files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("create temp dir");
        for (name, content) in files {
            let path = dir.path().join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create parent dirs");
            }
            let mut f = fs::File::create(&path).expect("create file");
            f.write_all(content.as_bytes()).expect("write content");
        }
        dir
    }

    // --- 2.1 tests: scan_spec_files ---

    #[test]
    fn test_scan_finds_cplx_files() {
        let dir = make_temp_specs(&[
            ("a.cplx", ""),
            ("sub/b.cplx", ""),
            ("readme.md", ""),
        ]);
        let files = scan_spec_files(dir.path()).unwrap();
        assert_eq!(files.len(), 2);
        assert!(files[0].ends_with("a.cplx"));
        assert!(files[1].ends_with("b.cplx"));
    }

    #[test]
    fn test_scan_empty_dir() {
        let dir = make_temp_specs(&[]);
        let files = scan_spec_files(dir.path()).unwrap();
        assert!(files.is_empty());
    }

    // --- 2.2 tests: parse_info_string ---

    #[test]
    fn test_parse_info_string_basic() {
        let path = Path::new("test.cplx");
        let attrs = parse_info_string("cplx id=foo kind=literal", path).unwrap();
        assert_eq!(attrs.id, "foo");
        assert_eq!(attrs.kind, ChunkKind::Literal);
        assert!(attrs.target.is_none());
        assert!(attrs.model.is_none());
        assert!(attrs.temperature.is_none());
    }

    #[test]
    fn test_parse_info_string_all_attrs() {
        let path = Path::new("test.cplx");
        let attrs = parse_info_string(
            r#"cplx id=gen kind=prompt target="src/my file.rs" model=gpt-4o temp=0.7"#,
            path,
        )
        .unwrap();
        assert_eq!(attrs.id, "gen");
        assert_eq!(attrs.kind, ChunkKind::Prompt);
        assert_eq!(attrs.target.unwrap(), PathBuf::from("src/my file.rs"));
        assert_eq!(attrs.model.unwrap(), "gpt-4o");
        assert!((attrs.temperature.unwrap() - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn test_parse_info_string_missing_id() {
        let path = Path::new("test.cplx");
        let err = parse_info_string("cplx kind=literal", path).unwrap_err();
        assert!(matches!(err, ComplixError::MissingAttribute { attribute, .. } if attribute == "id"));
    }

    #[test]
    fn test_parse_info_string_missing_kind() {
        let path = Path::new("test.cplx");
        let err = parse_info_string("cplx id=foo", path).unwrap_err();
        assert!(matches!(err, ComplixError::MissingAttribute { attribute, .. } if attribute == "kind"));
    }

    #[test]
    fn test_parse_info_string_invalid_kind() {
        let path = Path::new("test.cplx");
        let err = parse_info_string("cplx id=foo kind=magic", path).unwrap_err();
        assert!(matches!(err, ComplixError::ParseError { .. }));
    }

    // --- 2.3 tests: parse_cplx_file ---

    #[test]
    fn test_parse_cplx_file_single_literal() {
        let dir = make_temp_specs(&[(
            "test.cplx",
            "# My spec\n\n```cplx id=schema kind=literal\nCREATE TABLE users (id INT);\n```\n",
        )]);
        let chunks = parse_cplx_file(&dir.path().join("test.cplx")).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].id, "schema");
        assert_eq!(chunks[0].kind, ChunkKind::Literal);
        assert!(chunks[0].raw_template.contains("CREATE TABLE"));
        assert!(chunks[0].dependencies.is_empty());
    }

    #[test]
    fn test_parse_cplx_file_with_dependencies() {
        let content = r#"# Spec

```cplx id=base kind=literal
some base content
```

```cplx id=derived kind=prompt target=out.rs
Use this: {{chunk:base}} and also {{chunk:other}}
```
"#;
        let dir = make_temp_specs(&[("test.cplx", content)]);
        let chunks = parse_cplx_file(&dir.path().join("test.cplx")).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[1].id, "derived");
        assert_eq!(chunks[1].kind, ChunkKind::Prompt);
        assert_eq!(chunks[1].target, Some(PathBuf::from("out.rs")));
        assert_eq!(chunks[1].dependencies, vec!["base", "other"]);
    }

    #[test]
    fn test_parse_cplx_file_ignores_non_cplx_blocks() {
        let content = r#"
```rust
fn not_a_chunk() {}
```

```cplx id=real kind=literal
actual chunk
```
"#;
        let dir = make_temp_specs(&[("test.cplx", content)]);
        let chunks = parse_cplx_file(&dir.path().join("test.cplx")).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].id, "real");
    }

    // --- 2.4 tests: parse_all_specs & duplicate detection ---

    #[test]
    fn test_parse_all_specs_multiple_files() {
        let dir = make_temp_specs(&[
            ("a.cplx", "```cplx id=chunk_a kind=literal\nA\n```\n"),
            ("b.cplx", "```cplx id=chunk_b kind=literal\nB\n```\n"),
        ]);
        let chunks = parse_all_specs(dir.path()).unwrap();
        assert_eq!(chunks.len(), 2);
    }

    #[test]
    fn test_parse_all_specs_duplicate_id() {
        let dir = make_temp_specs(&[
            ("a.cplx", "```cplx id=dup kind=literal\nA\n```\n"),
            ("b.cplx", "```cplx id=dup kind=literal\nB\n```\n"),
        ]);
        let err = parse_all_specs(dir.path()).unwrap_err();
        assert!(matches!(err, ComplixError::DuplicateChunkId { id, .. } if id == "dup"));
    }
}
