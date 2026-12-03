use super::*;
use crate::projector::OpenAiProjector;
use aion_types::llm::LlmRequest;

fn request() -> LlmRequest {
    LlmRequest {
        model: "test".into(),
        system: "system".into(),
        messages: vec![],
        tools: vec![],
        max_tokens: None,
        thinking: None,
        reasoning_effort: Some("medium".into()),
    }
}

#[test]
fn chat_request_preserves_explicit_values_and_template_options() {
    let mut compat = ProviderCompat::openai_defaults();
    compat.generation = Some(
        serde_json::from_value(json!({
            "temperature": 0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0,
            "reasoning_effort": "max", "enable_thinking": false, "clear_thinking": true,
            "chat_template_kwargs": {"preserve_thinking": false}
        }))
        .unwrap(),
    );
    let body = OpenAiProjector::project(&request(), &compat).unwrap();
    assert_eq!(body["temperature"], 0.0);
    assert_eq!(body["top_p"], 0.95);
    assert_eq!(body["top_k"], 20);
    assert_eq!(body["presence_penalty"], 0.0);
    assert_eq!(body["reasoning_effort"], "max");
    assert_eq!(
        body["chat_template_kwargs"],
        json!({"enable_thinking":false,"clear_thinking":true,"preserve_thinking":false})
    );
    assert!(body.get("thinking").is_none());
    assert_eq!(body["model"], "test");
}

#[test]
fn unset_settings_do_not_add_sampling_or_template_fields() {
    let body = OpenAiProjector::project(&request(), &ProviderCompat::openai_defaults()).unwrap();
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
        "chat_template_kwargs",
        "enable_thinking",
    ] {
        assert!(body.get(key).is_none(), "{key}");
    }
}

#[test]
fn explicit_thinking_location_replaces_runtime_toggle() {
    for (location, key, expected) in [
        ("top_level", "enable_thinking", json!(false)),
        ("thinking_object", "thinking", json!({"type":"disabled"})),
    ] {
        let mut compat = ProviderCompat::openai_defaults();
        compat.generation =
            Some(serde_json::from_value(json!({"thinking_location": location,"enable_thinking":false})).unwrap());
        let mut request = request();
        request.thinking = Some(aion_types::llm::ThinkingConfig::Enabled { budget_tokens: 100 });
        let body = OpenAiProjector::project(&request, &compat).unwrap();
        assert_eq!(body[key], expected);
        assert!(body.get("chat_template_kwargs").is_none());
        if location == "top_level" {
            assert!(body.get("thinking").is_none());
        }
    }
}

#[test]
fn invalid_settings_fail_before_sending() {
    let mut compat = ProviderCompat::openai_defaults();
    compat.generation = Some(serde_json::from_value(json!({"top_p":2})).unwrap());
    assert!(
        OpenAiProjector::project(&request(), &compat)
            .unwrap_err()
            .to_string()
            .contains("top_p")
    );
}

#[test]
fn unsupported_protocols_do_not_silently_ignore_generation_settings() {
    let mut compat = ProviderCompat::openai_defaults();
    compat.generation = Some(serde_json::from_value(json!({"temperature":0.5})).unwrap());
    let error = crate::openai_responses_projector::OpenAiResponsesProjector::project(&request(), &compat).unwrap_err();
    let mapped = crate::projector::projection_to_provider_error(error);
    assert!(matches!(mapped, crate::ProviderError::Api { status: 400, .. }));
}
