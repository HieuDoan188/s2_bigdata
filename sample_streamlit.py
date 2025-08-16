import streamlit as st

st.title("Hello Streamlit 👋")
st.write("Đây là ứng dụng demo chạy bằng Streamlit trong môi trường Anaconda.")

positionFilter = st.sidebar.radio('MENU', ['Home page', 'Search engine', 'your basket'])

# Thêm input cơ bản
name = st.text_input("Nhập tên của bạn:")
if st.button("Chào"):
    st.success(f"Xin chào {name} 🎉")
