import re
import pandas as pd
import requests
import streamlit as st

@st.cache_data
def load_data():
    df = pd.read_csv(__file__.replace('app.py', 'recommendations.csv'), dtype=str, keep_default_na=False)
    return df.drop_duplicates('title').set_index('title')

@st.cache_data(ttl=86400, show_spinner=False)
def search_poster(title, year, key):
    name = re.sub(r' \(\d{4}\)$', '', title)   # remove the year we added to remakes
    params = {'api_key': key, 'query': name}
    if year:
        params['year'] = year
    r = requests.get('https://api.themoviedb.org/3/search/movie', params=params, timeout=10)
    r.raise_for_status()
    for movie in r.json()['results']:
        if movie.get('poster_path'):
            return 'https://image.tmdb.org/t/p/w500' + movie['poster_path']
    return None

def get_poster(title, year):
    try:
        return search_poster(title, year, st.secrets['TMDB_API_KEY'])
    except Exception:
        return None   # app still works without the poster

data = load_data()

st.title('Movie Recommender System')
movie = st.selectbox('Pick a movie', data.index)

if st.button('Recommend'):
    names = [data.loc[movie, f'rec{i}'] for i in range(1, 6)]
    for col, name in zip(st.columns(5), names):
        with col:
            poster = get_poster(name, data.loc[name, 'year'])
            if poster:
                st.image(poster)
            else:
                st.caption('No poster')
            st.write(name)

st.caption('This product uses the TMDB API but is not endorsed or certified by TMDB.')
