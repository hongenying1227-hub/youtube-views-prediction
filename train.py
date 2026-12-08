from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
FEATURES = ['likes','dislikes','comment_count','category_id']

def main():
    df = pd.read_csv(ROOT/'KRvideos.csv', encoding='latin1').dropna(subset=FEATURES+['views','video_id'])
    X, y = df[FEATURES], df['views']
    a,b = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,df.video_id))
    def pipeline(model):
        return make_pipeline(ColumnTransformer([('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['category_id'])],remainder='passthrough'),model)
    lr = pipeline(LinearRegression()).fit(X.iloc[a],y.iloc[a])
    rf = GridSearchCV(pipeline(RandomForestRegressor(random_state=42,n_jobs=2,max_depth=18)),{'randomforestregressor__n_estimators':[10,20],'randomforestregressor__min_samples_leaf':[2,5]},cv=GroupKFold(3),scoring='r2',n_jobs=1)
    rf.fit(X.iloc[a],y.iloc[a],groups=df.video_id.iloc[a])
    print('최적 설정:',rf.best_params_)
    for name,model in [('선형 회귀',lr),('랜덤 포레스트',rf.best_estimator_)]:
        p=model.predict(X.iloc[b]); print(name,'R²:',r2_score(y.iloc[b],p),'MAE:',mean_absolute_error(y.iloc[b],p),'RMSE:',mean_squared_error(y.iloc[b],p)**.5)
    joblib.dump({'model':rf.best_estimator_,'categories':sorted(X.iloc[a].category_id.unique().tolist())},ROOT/'model.joblib',compress=3)
if __name__=='__main__': main()
