from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def categorize_product(product_name):
    drinks = ['Pepsi', 'Aqua', 'Mountain Dew', 'Prigat', '7Up', 'Lipton', 'Mirinda']
    if any(drink in product_name for drink in drinks):
        return 'drink'
    
    main_dishes = ['Chicken Bao Buns', 'Mac & Cheese with Crispy Bacon', 
                   'Mac & Cheese with Jalapeno and Tomato Sauce']
    if product_name in main_dishes:
        return 'main_dish'

    if product_name.startswith('Extra '):
        return 'extra'
    
    standalone_sauces = ['Crazy Sauce', 'Cheddar Sauce', 'Extra Cheddar Sauce', 
                        'Garlic Sauce', 'Tomato Sauce', 'Blueberry Sauce', 
                        'Spicy Sauce', 'Pink Sauce']
    if product_name in standalone_sauces:
        return 'sauce'
    
    side_dishes = ['Mac & cheease', 'Baked potatoes', 'French fries', 
                   'Crazy Fries with Cheddar Sauce', 'Crazy Fries with Parmesan',
                   'Crazy Fries with Cheddar Sauce and bacon',
                   'Potatoes with Cheddar and Bacon Sauce',
                   'Potatoes with Feta', 'Potatoes with Cheddar Sauce',
                   'French Fries with Parmesan']
    if product_name in side_dishes:
        return 'side_dish'
    

    schnitzel_keywords = ['Schnitzel', 'schnitzel']
    if any(keyword in product_name for keyword in schnitzel_keywords):
        return 'schnitzel'

    if 'Salad' in product_name:
        return 'salad'
    
    desserts = ['Crazy peaches', 'Snails with walnuts and meringue']
    if product_name in desserts:
        return 'dessert'

    if product_name == 'Packaging':
        return 'packaging'
    


if __name__ == '__main__':
    df = pd.read_csv(PROJECT_ROOT / 'data/raw/transactions.csv')
    timestamp = pd.to_datetime(df['data_bon'])
    df['tip_zi'] = 'workday'
    df.loc[timestamp.dt.dayofweek >= 4, 'tip_zi'] = 'weekend'
    df['perioada_zilei'] = 'evening'
    df.loc[timestamp.dt.hour < 16, 'perioada_zilei'] = 'lunch'
    df.loc[timestamp.dt.hour < 12, 'perioada_zilei'] = 'morning'
    df['product_category'] = df['retail_product_name'].apply(categorize_product)
    df.to_csv(PROJECT_ROOT / 'data/intermediate/categorized_transactions.csv', index=False)


