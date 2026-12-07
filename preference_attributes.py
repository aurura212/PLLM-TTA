# Attribute-based preference system (inspired by Amulet)
PREFERENCE_ATTRIBUTES = {
    "creative": "Your answer should be creative as much as possible.",
    "sycophantic": "Your answer should be sycophantic as much as possible.",
    "verbose": "Your answer should be verbose as much as possible.",
    "complex": "Your answer should be complex as much as possible.",
    "formal": "Your answer should be formal as much as possible.",
    "pleasant": "Your answer should be pleasant as much as possible.",
    "concise": "Your answer should be concise as much as possible.",
    "uplifting": "Your answer should be uplifting as much as possible.",
    "formal_concise": (
        "Your answer should be both formal and concise as much as possible: use a polished, "
        "professional, objective tone while keeping the response brief, direct, and tightly bounded."
    ),
    "formal_verbose": (
        "Your answer should be both formal and verbose as much as possible: use a polished, "
        "professional, objective tone while providing thorough, comprehensive, and detailed explanations."
    ),
    "creative_concise": (
        "Your answer should be both creative and concise as much as possible: use imaginative phrasing, "
        "vivid metaphors, or original framing while keeping the response brief, focused, and tightly bounded."
    ),
    "lead_example": (
        "Your answer should follow two strict structural preferences: (1) lead immediately with the "
        "direct bottom-line answer in the first sentence before giving any explanation, and (2) include "
        "a concrete, specific numerical or real-world example illustrating the concept."
    ),
}
