from flask import Flask, request, jsonify, send_file
from predict_logic import get_prediction, rename_map_koi
from flask_cors import CORS
import numpy as np
import io

app = Flask(__name__)
CORS(app)

# --- Маршрут для отдачи HTML-файла (главная страница) ---
@app.route('/', methods=['GET'])
def serve_html():
    # Предполагается, что index.html находится в корневой папке или в папке 'static'
    # Для простоты положим index.html рядом с app.py
    try:
        return send_file('index.html')
    except FileNotFoundError:
        return "index.html не найден. Убедитесь, что он лежит рядом с app.py.", 404

# --- Маршрут для обработки предсказаний (принимает/отдает JSON) ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Получаем JSON-данные из запроса
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Неверный формат запроса: ожидается JSON.'}), 400

        # 2. Обрабатываем входные данные
        input_data = {}
        # Используем rename_map_koi, чтобы знать, какие поля искать и в какой формат конвертировать
        all_koi_keys = list(rename_map_koi.keys())
        
        for key in all_koi_keys:
            value = data.get(key)
            try:
                # Преобразование в float, np.nan для пустых или нулевых строк
                input_data[key] = float(value) if value is not None and str(value).strip() else np.nan
            except ValueError:
                # Если введен нечисловой символ
                input_data[key] = np.nan 

        # 3. Получение предсказания
        # source=0, так как форма запрашивает поля KOI
        prediction_result, probability = get_prediction(input_data, source=0) 

        # 4. Возвращаем результат в формате JSON
        return jsonify({
            'status': 'success',
            'prediction': prediction_result,
            'probability': probability
        })

    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({
            'status': 'error',
            'message': f"Ошибка при обработке предсказания: {str(e)}"
        }), 500

if __name__ == '__main__':
    # ВАЖНО: Установите port=5000, чтобы не было конфликтов
    app.run(debug=True, port=5000)
