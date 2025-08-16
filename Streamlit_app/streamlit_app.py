import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import zlib
import re
from datetime import datetime


from underthesea import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.metrics.pairwise import linear_kernel
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import sigmoid_kernel
from surprise import KNNWithMeans, KNNBasic
from surprise import Reader, Dataset, SVD, accuracy

from fuzzywuzzy import fuzz
from fuzzywuzzy import process

from surprise import SVD, accuracy
from surprise.model_selection import train_test_split, GridSearchCV

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth, fpmax

    # FUNCTION
@st.cache()
def get_link(link):
  return link.split('"')[1]
@st.cache()
# Get product title từ 1 từ khóa nhập vào và đề xuất các mặt hàng tương tự
def rec_cosine(user_input, cosine_sim):
    extracted = process.extract(user_input, choices, limit=1)
    product_name = extracted[0][0]

    idx = indices.product_ID.loc[indices.product_title == product_name].index[0]

    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sắp xếp giảm dần theo hệ tố tương tự & lấy 10 sp đầu
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    product_indices = [i[0] for i in sim_scores]
    df_return = df_product.loc[product_indices]
    return df_return

def show_item(df_show):
    link_images = list(df_show["link_product_image"])
    product_titles = list(df_show["product_title"])
    price = list(df_show["price"])

    cols = st.beta_columns(4)

    with cols[0]:
        i = 0
        form1 = st.form(key='form1')
        form1.image(link_images[i], width=150, caption=product_titles[i])
        submit_button = form1.form_submit_button("add to cart")
        
        form2 = st.form(key='form2')
        form2.image(link_images[i+4], width=150, caption=product_titles[i+4])
        form2.form_submit_button("add to cart")

        form3 = st.form(key='form3')
        form3.image(link_images[i+8], width=150, caption=product_titles[i+8])
        form3.form_submit_button("add to cart")

    with cols[1]:
        i = 1
        form4 = st.form(key='form4')
        form4.image(link_images[i], width=150, caption=product_titles[i])
        form4.form_submit_button("add to cart")

        form5 = st.form(key='form5')
        form5.image(link_images[i+4], width=150, caption=product_titles[i+4])
        form5.form_submit_button("add to cart")

        form6 = st.form(key='form6')
        form6.image(link_images[i+8], width=150, caption=product_titles[i+8])
        form6.form_submit_button("add to cart")

    with cols[2]:
        i = 2
        form7 = st.form(key='form7')
        form7.image(link_images[i], width=150, caption=product_titles[i])
        form7.form_submit_button("add to cart")

        form8 = st.form(key='form8')
        form8.image(link_images[i+4], width=150, caption=product_titles[i+4])
        form8.form_submit_button("add to cart")

        form9 = st.form(key='form9')
        form9.image(link_images[i+8], width=150, caption=product_titles[i+8])
        form9.form_submit_button("add to cart")

    with cols[3]:
        i = 3
        form10 = st.form(key='form10')
        form10.image(link_images[i], width=150, caption=product_titles[i])
        form10.form_submit_button("add to cart")

        form11 = st.form(key='form11')
        form11.image(link_images[i+4], width=150, caption=product_titles[i+4])
        form11.form_submit_button("add to cart")

        form12 = st.form(key='form12')
        form12.image(link_images[i+8], width=150, caption=product_titles[i+8])
        form12.form_submit_button("add to cart")

@st.cache()
def tokenizer(row):
    return word_tokenize(row, format="text")

# extract data and train model
@st.cache()
def pre_search_engine(df_content):
    df_content.product_description = df_content.product_description.apply(tokenizer)

    # Sử dụng thư viện vietnam_stopword tham khảo từ
    # link github: https://stopwords.github.io/vietnamese-stopwords/

    stop_word_path = "vietnam_stopword.txt"
    vie_stop_word_f = open(stop_word_path, 'r', encoding='utf-8')
    vie_stop_word = vie_stop_word_f.readlines()
    vie_stop_word = [i.replace('\n', '') for i in vie_stop_word]

    tf_idf = TfidfVectorizer(max_features=15000, sublinear_tf=True , stop_words=vie_stop_word)
    # fit_transform
    tf_idf_transformed = tf_idf.fit_transform(df_content['product_description'])
    tf_idf_df = pd.DataFrame(tf_idf_transformed.toarray(), columns=tf_idf.get_feature_names()).add_prefix('TFIDF_')
    cosine_sim = cosine_similarity(tf_idf_df, tf_idf_df)
    return cosine_sim

st.title('RECOMMENDATION FOR ECOMMERCE')
st.markdown('Data collect from shopee.vn')

# input data
df_shopee = pd.read_csv('data_shopee_clean.csv')
df_user = pd.read_csv("df_user.csv")
df_product = pd.read_csv("df_product.csv")

positionFilter = st.sidebar.radio('MENU', ['Home page', 'Search engine', 'your basket'])

    # CONTENT BASE RECOMMENDATION

if positionFilter == 'Search engine':
    # Alternative syntax, declare a form and use the returned object
    form = st.sidebar.form(key='Search Engine')
    get_product = form.text_input(label='Input your item')
    submit_button = form.form_submit_button(label='Submit')
    df_content = df_shopee[["sub_categ_level_1", "sub_categ_level_2", "product_ID","product_title", "product_description", "price"]]
     # Xây dựng tên của các sản phẩm để làm đầu vào
    indices = df_content[["product_ID", "product_title"]]
    # loại bỏ các kí tự đặc biệt và số
    vie_pattern = '[^a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệóòỏõọôốồổỗộơớờởỡợíìỉĩịúùủũụưứừửữựýỳỷỹỵđA-ZAÁÀẠÃẢĂẮẰẲẴẶÂẦẤẪẨẬEÉÈẸẼẺÊỀẾỆỄỂOÒÓỎÕỌÔỐỒỔỖỘƠỜỚỠỞỢIÌÍỈỊĨUÙÚỤŨỦƯỮỬỰỪỨYỲÝỶỸỴĐ]'
    indices['product_title'] = indices['product_title'].str.replace(vie_pattern, ' ')

    # đưa về dạng chữ thường
    indices['product_title'] = df_shopee['product_title'].str.lower()
    choices = list(indices.product_title)

    cosine_sim = pre_search_engine(df_content)
    result_rec_cosine = rec_cosine(get_product, cosine_sim)
    # st.form_submit_button returns True upon form submit
    if submit_button:
        show_item(result_rec_cosine.head(12))


    # ASSOCIATION RULE 
    #     - Get common item
    #     - Get recomment item with high freq buy together 

if positionFilter == 'Home page':  # show các sp được mua nhiều và cho phép kh add vào basket 
    st.header('Các sản phẩm thường được mua nhiều')

    # association rule
    dataset = df_user.groupby("user_ID")["product_ID"].apply(list)
    # Get unique user
    user_dict = {}
    count = 0

    for user in df_user["user_ID"]:
        if user not in user_dict:
            user_dict[user] = 1
        else:
            user_dict[user] += 1
        count+=1

    te = TransactionEncoder()
    te_ary = te.fit(dataset).transform(dataset)
    df = pd.DataFrame(te_ary, columns=te.columns_, index = user_dict.keys())
    df_train = df[:]

    freq_items = fpgrowth(df_train, min_support=0.00008, use_colnames=True)

    a = [list(i) for i in list(freq_items.head(12)["itemsets"])]
    flatten = [item for sublist in a for item in sublist]
    df_show = df_product.loc[df_product.product_ID.isin(flatten)]
    show_item(df_show)