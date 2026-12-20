import requests

if __name__ == '__main__':
    URL = 'http://localhost:5000/predict'

    # 4 признака — под формат, который ожидает модель (reshape(1, 4))
    features = [1, 1, 1, 21.121217366373163]

    response = requests.post(URL, json=features)
    print(response.status_code)
    print(response.json())
