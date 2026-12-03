use super::*;
use serde_json::json;

#[test]
fn reject_invalid_and_duplicate_settings() {
    for value in [
        json!({"temperature": -0.1}),
        json!({"top_p": 1.1}),
        json!({"presence_penalty": 3}),
        json!({"reasoning_effort": "bogus"}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
    ] {
        let settings: GenerationSettings = serde_json::from_value(value).unwrap();
        assert!(settings.validate().is_err());
    }
    assert!(serde_json::from_value::<GenerationSettings>(json!({"top_k": -1})).is_err());
    assert!(serde_json::from_value::<GenerationSettings>(json!({"chat_template_kwargs": []})).is_err());
    assert!(serde_json::from_value::<GenerationSettings>(json!({"model": "override"})).is_err());
}

#[test]
fn zero_false_and_unset_remain_distinct_after_roundtrip() {
    let settings: GenerationSettings =
        serde_json::from_value(json!({"temperature": 0, "enable_thinking": false})).unwrap();
    settings.validate().unwrap();
    let value = serde_json::to_value(settings).unwrap();
    assert_eq!(value["temperature"], 0.0);
    assert_eq!(value["enable_thinking"], false);
    assert!(value.get("top_p").is_none());
}
