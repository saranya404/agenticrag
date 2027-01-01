from app.agent import graph as agent_module

def test_receive_question_adds_user_message():
    state = {
        "question":"What is deep learning?",
        "history": [
            {
                "role": "user",
                "content": "What is machine learning?0"
            },
            {
                "role": "assistant",
                "content": "Machine learning is a branch of AI"
            }
        ],
        "retries": 1,
        "clarified": True
    }
    
    result =  agent_module.receive_question(state)
    
    assert result["search_query"] == "What is deep learning?"
    assert result["retries"] == 0
    
    assert len(result["history"]) == 3
    assert result["history"][-1]["role"] == "user"
    assert result["history"][-1]["content"] == "What is deep learning?"
    

def test_check_ambiguity_rewritten():
    state = {
        "question": "Can you compare them?",
        "history": [
            {
                "role": "user",
                "content": "What is machine learning?"
            },
            {
                "role": "assistant",
                "content": "Machine learning is a branch of AI."
            },
            {
                "role": "user",
                "content": "What is deep learning?"
            }
        ],
        "clarified": False
    }

    result = agent_module.check_ambiguity(state)

    print("\nGemini result:", result)

    assert result["needs_clarification"] is False

    assert "search_query" in result

    rewritten = result["search_query"].lower()

    assert "machine learning" in rewritten
    assert "deep learning" in rewritten