// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Workload runners for E2E tiered cache validation

use serde::{Deserialize, Serialize};
use serde_json::json;

/// Chat completion request payload
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// Run a single chat completion request
pub async fn send_chat_request(
    api_url: &str,
    messages: Vec<Message>,
    max_tokens: u32,
) -> Result<String, String> {
    let url = format!("{}/v1/chat/completions", api_url);

    let request = ChatRequest {
        model: "qwen".to_string(),
        messages,
        max_tokens: Some(max_tokens),
        temperature: Some(0.7),
    };

    let client = reqwest::Client::new();
    let response = client
        .post(&url)
        .json(&request)
        .send()
        .await
        .map_err(|e| format!("Request failed: {}", e))?;

    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|e| format!("Failed to read response: {}", e))?;

    if !status.is_success() {
        return Err(format!("Request failed with status {}: {}", status, text));
    }

    Ok(text)
}

/// WL-02: Multi-turn chat (5 turns, 256 tokens/turn)
pub async fn run_workload_02(api_url: &str) -> Result<(), String> {
    let mut messages = vec![Message {
        role: "system".to_string(),
        content: "You are a helpful assistant.".to_string(),
    }];

    // Turn 1
    messages.push(Message {
        role: "user".to_string(),
        content: "Tell me about Rust programming language.".to_string(),
    });
    send_chat_request(api_url, messages.clone(), 256).await?;
    messages.push(Message {
        role: "assistant".to_string(),
        content: "Rust is a systems programming language...".to_string(), // Placeholder
    });

    // Turn 2
    messages.push(Message {
        role: "user".to_string(),
        content: "What are its key features?".to_string(),
    });
    send_chat_request(api_url, messages.clone(), 256).await?;
    messages.push(Message {
        role: "assistant".to_string(),
        content: "Key features include memory safety...".to_string(),
    });

    // Turn 3
    messages.push(Message {
        role: "user".to_string(),
        content: "How does it compare to C++?".to_string(),
    });
    send_chat_request(api_url, messages.clone(), 256).await?;
    messages.push(Message {
        role: "assistant".to_string(),
        content: "Compared to C++...".to_string(),
    });

    // Turn 4
    messages.push(Message {
        role: "user".to_string(),
        content: "What about performance?".to_string(),
    });
    send_chat_request(api_url, messages.clone(), 256).await?;
    messages.push(Message {
        role: "assistant".to_string(),
        content: "Performance is comparable...".to_string(),
    });

    // Turn 5
    messages.push(Message {
        role: "user".to_string(),
        content: "Thank you for the explanation.".to_string(),
    });
    send_chat_request(api_url, messages.clone(), 256).await?;

    Ok(())
}

/// WL-04: Agentic coding long (8K input, 500+ output, 3+ turns)
pub async fn run_workload_04(api_url: &str) -> Result<(), String> {
    // Large system prompt with tool schemas
    let system_prompt = format!(
        "You are an expert coding assistant. Available tools:\n{}\n\nRepository context:\n{}",
        generate_tool_schemas(10),
        generate_repo_context(6000) // ~6K tokens of fake repo snippets
    );

    let mut messages = vec![Message {
        role: "system".to_string(),
        content: system_prompt,
    }];

    // Turn 1: Long query with file context
    messages.push(Message {
        role: "user".to_string(),
        content: format!(
            "I need help refactoring this code:\n{}\n\nWhat improvements can you suggest?",
            generate_code_snippet(1000)
        ),
    });
    send_chat_request(api_url, messages.clone(), 500).await?;
    messages.push(Message {
        role: "assistant".to_string(),
        content: "Here are several refactoring suggestions...".to_string(),
    });

    // Turn 2: Follow-up with more context
    messages.push(Message {
        role: "user".to_string(),
        content: format!(
            "Can you also review this related module?\n{}",
            generate_code_snippet(800)
        ),
    });
    send_chat_request(api_url, messages.clone(), 500).await?;
    messages.push(Message {
        role: "assistant".to_string(),
        content: "For this module, I recommend...".to_string(),
    });

    // Turn 3: Implementation request
    messages.push(Message {
        role: "user".to_string(),
        content: "Implement the changes you suggested.".to_string(),
    });
    send_chat_request(api_url, messages.clone(), 500).await?;

    Ok(())
}

/// WL-08: FULL SKIP (repeated identical prompt, logits cache validation)
pub async fn run_workload_08(api_url: &str) -> Result<(), String> {
    let messages = vec![Message {
        role: "user".to_string(),
        content: "What is 2+2?".to_string(),
    }];

    // First call: cold (no cache)
    send_chat_request(api_url, messages.clone(), 32).await?;

    // Wait briefly for cache to settle
    tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

    // Second call: should hit tier-2 with logits
    send_chat_request(api_url, messages.clone(), 32).await?;

    Ok(())
}

/// WL-09: Multi-session concurrency (4× 1K tokens)
pub async fn run_workload_09(api_url: &str) -> Result<(), String> {
    // Send 4 concurrent requests with different prompts
    let tasks: Vec<_> = (0..4)
        .map(|i| {
            let api_url = api_url.to_string();
            tokio::spawn(async move {
                let messages = vec![Message {
                    role: "user".to_string(),
                    content: format!(
                        "Session {}: Explain this topic in detail:\n{}",
                        i,
                        generate_text(900) // ~1K tokens total
                    ),
                }];
                send_chat_request(&api_url, messages, 128).await
            })
        })
        .collect();

    // Wait for all requests to complete
    for task in tasks {
        task.await
            .map_err(|e| format!("Task join error: {}", e))??;
    }

    Ok(())
}

// Helper functions to generate realistic workload content

fn generate_tool_schemas(count: usize) -> String {
    (0..count)
        .map(|i| {
            format!(
                r#"
Tool {}: {{
    "name": "tool_{}",
    "description": "Performs operation {} on the codebase",
    "parameters": {{
        "type": "object",
        "properties": {{
            "path": {{"type": "string"}},
            "content": {{"type": "string"}}
        }}
    }}
}}"#,
                i, i, i
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn generate_repo_context(target_chars: usize) -> String {
    let snippet = r#"
// File: src/cache/radix.rs
pub struct RadixTree {
    root: Arc<RwLock<RadixNode>>,
    block_release: Mutex<Option<BlockReleaseCallback>>,
    gdn_release: Mutex<Option<GdnReleaseCallback>>,
    prefix_hits: AtomicU64,
    // ... more fields
}

impl RadixTree {
    pub fn match_prefix_and_lock(&self, query: &[TokenId]) -> MatchResult {
        let mut current = self.root.clone();
        let mut matched_len = 0usize;
        loop {
            let next = current.read().unwrap().children.get(&query[matched_len]).cloned();
            match next {
                Some(child) => { current = child; matched_len += 1; }
                None => break,
            }
        }
        MatchResult { matched_len, .. }
    }
}
"#;

    let mut result = String::new();
    while result.len() < target_chars {
        result.push_str(snippet);
    }
    result.truncate(target_chars);
    result
}

fn generate_code_snippet(target_chars: usize) -> String {
    let snippet = r#"
fn process_data(input: &[u8]) -> Result<Vec<u8>, Error> {
    let mut output = Vec::new();
    for chunk in input.chunks(1024) {
        let processed = transform(chunk)?;
        output.extend_from_slice(&processed);
    }
    Ok(output)
}
"#;

    let mut result = String::new();
    while result.len() < target_chars {
        result.push_str(snippet);
    }
    result.truncate(target_chars);
    result
}

fn generate_text(target_chars: usize) -> String {
    let filler = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. \
                  Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. ";

    let mut result = String::new();
    while result.len() < target_chars {
        result.push_str(filler);
    }
    result.truncate(target_chars);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_helpers() {
        let tools = generate_tool_schemas(3);
        assert!(tools.contains("Tool 0"));
        assert!(tools.contains("Tool 2"));

        let repo = generate_repo_context(1000);
        assert!(repo.len() <= 1000);
        assert!(repo.contains("RadixTree"));

        let code = generate_code_snippet(500);
        assert!(code.len() <= 500);

        let text = generate_text(300);
        assert!(text.len() <= 300);
    }
}
