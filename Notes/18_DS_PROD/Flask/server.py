from flask import Flask, request, jsonify
import datetime
import numpy as np
now = datetime.datetime.now()

app = Flask(__name__)

@app.route('/hello')
def hello_func():
    name = request.args.get('name')
    return f'hello {name}!'

@app.route('/')
def index():
    return "Test message. The server is running"

@app.route('/time')
def current_time():
    now = datetime.datetime.now()
    return f'Сейчас {now}'

@app.route('/add', methods=['POST'])
def add():
    num = request.json.get('num')
    if num > 10:
        return 'too much', 400
    return jsonify({
        'result': num + 1
    })
    

if __name__ == '__main__':
    app.run(host='localhost', port=5000)