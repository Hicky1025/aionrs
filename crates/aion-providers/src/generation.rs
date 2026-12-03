use crate::projector::ProjectionError;
use aion_config::compat::ProviderCompat;
use aion_types::generation::ThinkingLocation;
use serde_json::{Value, json};

pub(crate) fn apply_generation_settings(body: &mut Value, compat: &ProviderCompat) -> Result<(), ProjectionError> {
    let Some(settings) = &compat.generation else {
        return Ok(());
    };
    settings.validate().map_err(ProjectionError::GenerationSettings)?;
    if let Some(v) = settings.temperature {
        body["temperature"] = json!(v);
    }
    if let Some(v) = settings.top_p {
        body["top_p"] = json!(v);
    }
    if let Some(v) = settings.top_k {
        body["top_k"] = json!(v);
    }
    if let Some(v) = settings.presence_penalty {
        body["presence_penalty"] = json!(v);
    }
    if let Some(v) = &settings.reasoning_effort {
        body["reasoning_effort"] = json!(v);
    }
    let mut kwargs = settings.chat_template_kwargs.clone().unwrap_or_default();
    if let Some(v) = settings.clear_thinking {
        kwargs.insert("clear_thinking".into(), json!(v));
    }
    if let Some(v) = settings.enable_thinking {
        // Explicit model settings take precedence over the runtime thinking toggle.
        if let Some(object) = body.as_object_mut() {
            object.remove("thinking");
        }
        match settings.thinking_location {
            ThinkingLocation::ChatTemplate => {
                kwargs.insert("enable_thinking".into(), json!(v));
            }
            ThinkingLocation::TopLevel => body["enable_thinking"] = json!(v),
            ThinkingLocation::ThinkingObject => body["thinking"] = json!({"type": if v {"enabled"} else {"disabled"}}),
        }
    }
    if !kwargs.is_empty() {
        body["chat_template_kwargs"] = json!(kwargs);
    }
    Ok(())
}

#[cfg(test)]
#[path = "generation_test.rs"]
mod tests;
