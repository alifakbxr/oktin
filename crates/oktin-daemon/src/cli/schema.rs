pub fn cmd_schema() {
    println!(
        r#"{{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Oktin Protocol Schemas (v0.1.2)",
  "type": "object",
  "properties": {{
    "kv_mode": {{ "type": "string", "enum": ["bf16", "q8", "k8v4", "turbo"] }},
    "zdr_mode": {{ "type": "string", "enum": ["strict", "ephemeral", "standard"] }},
    "trim_level": {{ "type": "integer", "minimum": 0, "maximum": 4 }},
    "default_max_tokens": {{ "const": {} }},
    "error_code": {{
      "type": "string",
      "enum": [
        "MODEL_NOT_FOUND",
        "CACHE_CORRUPT",
        "OUT_OF_MEMORY",
        "VRAM_EXHAUSTED",
        "BACKEND_FALLBACK",
        "UNSUPPORTED_ARCH",
        "INVALID_REQUEST",
        "CANCELLED",
        "ZDR_POLICY_BLOCK",
        "THERMAL_THROTTLE",
        "INTERNAL_ERROR"
      ]
    }}
  }}
}}"#,
        oktin_protocol::DEFAULT_MAX_TOKENS
    );
}
