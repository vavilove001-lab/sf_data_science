import hashlib
import requests

if __name__ == '__main__':
    r = requests.post('http://localhost:5000/predict',
                      json=[1, 1, 1, 21.121217366373163])
    r.raise_for_status()

    if int(r.json()['prediction'] * 10000) == 131313:
        print('secret code3:', hashlib.md5(requests.__name__.encode()).hexdigest()[:5])
    else:
        print('wrong answer')
