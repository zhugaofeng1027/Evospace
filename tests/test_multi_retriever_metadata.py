from evolvemem.multi_retriever import MultiViewIndex


def test_location_list_populates_each_structured_location():
    index = MultiViewIndex([
        {
            "content": "Alice may work in New York or Chicago.",
            "persons": ["Alice"],
            "location": ["New York", "Chicago"],
            "entities": [],
            "topic": "career plans",
        },
    ])

    assert index.location_index["new york"] == {0}
    assert index.location_index["chicago"] == {0}
