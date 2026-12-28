from econ_agent.agent.ima import library_page

def test_ima_page_shapes():
    page = library_page({"info_list":[],"next_cursor":"two","is_end":False})
    assert page["cursor"]=="two" and not page["items"]
    for data in [{"info_list":[{"id":"a","name":"研究"}]},
                 {"knowledge_base_list":[{"knowledge_base_id":"a","knowledge_base_name":"研究"}]},
                 {"info_list":[{"knowledge_base_info":{"id":"a","name":"研究"}}]}]:
        page=library_page(dict(data,is_end=True,next_cursor="unused"))
        assert page["items"]==[{"id":"a","name":"研究"}] and not page["cursor"]
    page=library_page({"info_list":[{"other":"value"}]})
    assert page["raw"]==1 and not page["items"]
