from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/location', methods=['POST'])
def location():

    data = request.json

    lat = data['latitude']
    lon = data['longitude']

    print("Latitude:", lat)
    print("Longitude:", lon)

    return jsonify({
        "message": "Location received"
    })

app.run(host='0.0.0.0', port=5000)