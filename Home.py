"""Start file of the web app: streamlit run Home.py"""

import streamlit as st

from views import custom, home

st.set_page_config(page_title="Vehicle type checker", page_icon=":material/toll:")


def own_data(task):
    def page():
        custom.render(task)

    page.__name__ = task  # gives each page its own address
    return page


st.navigation(
    {
        "Demo": [st.Page(home.render, title="Vehicle type checker", url_path="home", default=True)],
        "Use your own data": [
            st.Page(own_data(t), title=t.capitalize(), url_path=t)
            for t in ("regression", "classification", "clustering")
        ],
    }
).run()
