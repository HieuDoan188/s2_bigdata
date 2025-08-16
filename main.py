import pandas as pd


file_path = 'shopee_data_new_comment_only.csv'
df = pd.read_csv(file_path)

user_clean_lst = []
for i in range(len(df["user"])):
  user_temp = [user.rstrip('\\\'"\'').lstrip('\'"\\\'') for user in df["user"].str.rstrip(']').str.lstrip('[').str.replace(" ","").str.split(",")[i]]
  user_clean_lst.append(user_temp)

df["user"] = user_clean_lst
df["review_star"] = df["review_star"].str.rstrip(']').str.lstrip('[').str.split(',')
df["user_commnent"] = df["user_commnent"].str.rstrip(']').str.lstrip('[').str.split(',')


