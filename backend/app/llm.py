import json
from openai import OpenAI

client = OpenAI()

def generate_explanation_structured(review, rating):
    prompt = f"""
    You are a sentiment analysis assistant.

    Task:
    - Explain the given rating based on the review
    - Keep the explanation consistent with the rating
    
    IMPORTANT RULES:
    - Do NOT change the rating
    - Output MUST be valid JSON only (no extra text)
    - Do NOT include markdown or explanations outside JSON
    - key_points MUST be an array of strings only
    - DO NOT use numbered keys (e.g., 0:, 1:)
    - DO NOT include objects inside key_points
    
    Return JSON:
    - sentiment (positive / neutral / negative)
    - key_points (list)
    - explanation (short sentence)
    
    EXAMPLE OUTPUT:
    {{
      "sentiment": "neutral",
      "key_points": [
        "likes product",
        "expected more features"
      ],
      "explanation": "The review contains both positive feedback and unmet expectations."
    }}
    
    Review: "{review}"
    Rating: {rating}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        response_format = {"type": "json_object"}
    )
    print(response)

    return json.loads(response.choices[0].message.content)


def generate_with_few_shot(review, rating):
    messages = [
        {"role": "system", "content": """You are a strict sentiment analysis expert.

        Your task:
        - Understand the review
        - Determine sentiment
        - Assign a reasonable rating
        
        Guidelines:
        - Positive sentiment usually corresponds to rating 4 or 5
        - Neutral sentiment usually corresponds to rating 3
        - Negative sentiment usually corresponds to rating 1 or 2
        
        Be consistent between sentiment and rating
        
        Return JSON:
        - rating (1 - 5)
        - sentiment (positive / neutral / negative)
        - key_points (list)
        - explanation (short sentence)
        """
         },

        {
            "role": "user",
            "content": """Review: "Good, I like this product very much."
            Output:
            {
              "rating": 5,
              "sentiment": "positive",
              "key_points": ["likes product"],
              "explanation": "Clearly positive sentiment"
            }
            """
        },

        {"role": "user", "content": f"""Review: "{review}"\nRating: {rating}\nOutput JSON:"""}
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.2,
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)