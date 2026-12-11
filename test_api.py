# test_api.py - calls the two endpoints of the running app (local or Docker)
# usage: python test_api.py            (default http://localhost:5000)
#        python test_api.py http://host:port
import json, sys, urllib.request, urllib.error

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"


def post(route, file_name):
    body = open(file_name, "rb").read()
    req = urllib.request.Request(BASE + route, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            print(route, r.status, json.loads(r.read()))
    except urllib.error.HTTPError as e:
        print(route, e.code, json.loads(e.read()))


post("/predict_price", "price.json")
post("/predict_gear_type", "gear.json")
post("/predict_price", "gear.json")     # wrong body on purpose -> 400 with the missing fields
