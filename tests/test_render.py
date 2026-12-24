from course_rag.render import highlight, snippet


def test_highlight_marks_question_words_but_not_stopwords():
    text = "The chain rule is a rule for composite functions"
    marked = highlight(text, "What is the Chain Rule?", "[", "]")
    assert marked == "The [chain] [rule] is a [rule] for composite functions"


def test_snippet_centres_on_the_matching_words():
    text = "filler " * 100 + "the squeeze theorem bounds a function " + "filler " * 100
    result = snippet(text, "squeeze theorem", width=120)
    assert "squeeze theorem" in result
    assert len(result) < 130


def test_snippet_leaves_short_text_alone():
    assert snippet("two\nlines", "lines") == "two lines"
