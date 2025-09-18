import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score
from joblib import load,dump

#reading titanic Dataset
df_original=pd.read_csv("Titanic-Dataset.csv")


imp1=SimpleImputer(strategy='median') #creating imputer object

 #creating dataframe with number category
df_num_cat=df_original.select_dtypes(include=[np.number])


X1=imp1.fit_transform(df_num_cat) #X1 is 2d numpy array with imputed values
df_num_cat_imputed=pd.DataFrame(X1,columns=df_num_cat.columns,index=df_num_cat.index) #df_num_cat_imputed is a dataframe with imputed numeric column

df_num_cat=df_num_cat_imputed  #replaced original numeric dataframe with imputed numeric dataframe

df_original["Age"]=df_original["Age"].fillna(df_original["Age"].median())
df_original["Age_category"]=pd.cut(df_original["Age"],bins=[0,20,40,60,80],labels=[1,2,3,4]) #created age_category column
df_original["Age_category"]=pd.to_numeric(df_original["Age_category"])


df_original["Ticket"]=df_original["Ticket"].str.split(" ").str[-1]  #keep the second part after the space of ticket column

one_enc=OneHotEncoder(sparse_output=False)  #created OneHotEncoder Obj
X3=one_enc.fit_transform(df_original[["Sex","Embarked"]])  #X3 is 2d numpy array and one_enc applied on sex and embarked column

encoded_columns=pd.DataFrame(X3,columns=one_enc.get_feature_names_out(["Sex","Embarked"]),index=df_original.index) #created encoded column of sex and embarked


df_encoded=pd.concat([df_original,encoded_columns],axis=1)

df_encoded.drop(["Sex","Embarked","Age","Name"],axis=1,inplace=True)

df_encoded["Cabin"].fillna('U',inplace=True)

for i in range(len(df_encoded)):
    dck=df_encoded.loc[i,"Cabin"]
    df_encoded.loc[i,"Deck"]=dck[0]
   

df_encoded.drop("Cabin",axis=1,inplace=True)
deck_mapping={'A':1,'B':2,'C':3,'D':4,'E':5,'F':6,'G':7,'T':8,'U':0}
df_encoded["Deck"]=df_encoded["Deck"].map(deck_mapping)

df_encoded.drop("Ticket",axis=1,inplace=True)

spl=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

for train_index,test_index in spl.split(df_encoded,df_encoded["Age_category"]):
    train_set=df_encoded.loc[train_index]
    test_set=df_encoded.loc[test_index]

train_set_label=train_set["Survived"]
train_set.drop("Survived",axis=1,inplace=True)
train_set_feature=train_set


test_set_label=test_set["Survived"]
test_set.drop("Survived",axis=1,inplace=True)
test_set_feature=test_set




clf=RandomForestClassifier()


clf.fit(train_set_feature,train_set_label)

pred=clf.predict(test_set_feature)

Accuracy=cross_val_score(clf,train_set_feature,train_set_label,scoring="accuracy",cv=10)

rmse=np.sqrt(mean_squared_error(test_set_label,pred))

print(f"The Accuracy of Model is:{Accuracy}")
print(f"The RMSE of Model is:{rmse}")

dump(clf,"Titanic_Random_forest_clf.joblib")