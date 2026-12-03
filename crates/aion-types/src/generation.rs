//! Explicit per-model generation overrides. Omitted fields preserve server defaults.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clear_thinking: Option<bool>,
    #[serde(default)]
    pub thinking_location: ThinkingLocation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Map<String, Value>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLocation {
    #[default]
    ChatTemplate,
    TopLevel,
    ThinkingObject,
}

impl GenerationSettings {
    /// Validate at configuration boundaries and again before sending a request.
    pub fn validate(&self) -> Result<(), &'static str> {
        for (value, min, max, error) in [
            (self.temperature, 0.0, 2.0, "temperature must be between 0 and 2"),
            (self.top_p, 0.0, 1.0, "top_p must be between 0 and 1"),
            (
                self.presence_penalty,
                -2.0,
                2.0,
                "presence_penalty must be between -2 and 2",
            ),
        ] {
            if value.is_some_and(|v| !v.is_finite() || v < min || v > max) {
                return Err(error);
            }
        }
        if self
            .reasoning_effort
            .as_deref()
            .is_some_and(|v| !["none", "minimal", "low", "medium", "high", "xhigh", "max"].contains(&v))
        {
            return Err("unsupported reasoning_effort value");
        }
        if let Some(kwargs) = &self.chat_template_kwargs {
            if kwargs.contains_key("enable_thinking") || kwargs.contains_key("clear_thinking") {
                return Err("use the dedicated thinking controls instead of duplicate template keys");
            }
            if serde_json::to_vec(kwargs)
                .map_err(|_| "invalid template options")?
                .len()
                > 16384
            {
                return Err("chat_template_kwargs must not exceed 16 KiB");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "generation_test.rs"]
mod tests;
