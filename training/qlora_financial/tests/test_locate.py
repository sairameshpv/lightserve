from training.qlora_financial.locate import cell_value, find_cells, label

TABLE = [["", "2019", "2018"],
         ["net sales", "$ 1,276", "$ 1,250"],
         ["cost of sales", "(14,299)", "250"],
         ["gross margin", "12.5%", "-"],
         ["other", "250", ""]]


def test_cell_values_read_like_a_report():
    assert cell_value("$ 1,276") == 1276.0
    assert cell_value("(14,299)") == -14299.0      # brackets = negative
    assert cell_value("12.5%") == 12.5             # kept as written, not turned into 0.125
    assert cell_value("-") is None and cell_value("") is None and cell_value("net sales") is None


def test_a_number_is_found_in_its_row_and_column_whatever_its_sign():
    assert find_cells(1276, TABLE) == [(1, 1)]
    assert find_cells(14299, TABLE) == [(2, 1)]    # programs use the size; the table shows (14,299)
    assert find_cells(12.5, TABLE) == [(3, 1)]
    assert find_cells(999, TABLE) == []
    assert label(TABLE, 1, 1) == "net sales, 2019" and label(TABLE, 2, 2) == "cost of sales, 2018"


def test_a_repeated_number_is_narrowed_by_the_known_rows():
    assert find_cells(250, TABLE) == [(2, 2), (4, 1)]
    assert find_cells(250, TABLE, rows={4}) == [(4, 1)]


def test_column_headers_can_sit_below_a_heading_row():
    t = [["", "Year ended", ""], ["", "2019", "2018"], ["revenue", "5", "6"]]
    assert label(t, 2, 1) == "revenue, 2019" and label(t, 2, 2) == "revenue, 2018"


def test_values_lines_say_where_each_number_comes_from():
    from training.qlora_financial.locate import values_lines
    text = "total debt was $ 3.4 billion at year end , up from last year ."
    lines = values_lines(["1276", "3.4", "250", "77"], TABLE, text)
    assert lines == ["- net sales, 2019 = 1276",                       # one cell: row and column
                     "- from the text = 3.4",                          # in the text: no quote (v4.1)
                     "- 250",                                          # two cells: no guess
                     "- 77"]                                           # nowhere: listed as is
    assert values_lines(["250"], TABLE, text, rows={4}) == ["- other, 2019 = 250"]  # known row decides


def test_labels_keep_years_but_drop_other_numbers():
    # v4.1: a label with a stray number in it ("$ 201808") taught the model to pick wrong numbers
    t = [["", "ending balance as of november 28 2008 $ 201808"], ["cash ( 1 )", "139549"]]
    assert label(t, 1, 1) == "cash, ending balance as of november 2008"


def test_labels_keep_dates():
    t = [["", "12/31/2012", "12/31/2011"], ["alternatives", "109795", "104948"]]
    assert label(t, 1, 1) == "alternatives, 12/31/2012" and label(t, 1, 2) == "alternatives, 12/31/2011"
