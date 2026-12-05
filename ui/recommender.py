"""
화면이 부르는 5개 함수. 지금은 data/recipes_demo.json으로 동작하는 데모 구현이다.
실제 모델을 붙일 때는 이 파일의 함수 본문만 바꾸면 된다. 함수 이름과 반환 형태는 그대로 둔다.
server.py가 이 함수들을 /api/... 경로에 연결한다.

    list_recipes()                                -> [{id, name}]
    get_recipe(recipe_id)                         -> {id, name, ingredients, steps}
    get_substitutes(recipe_id, ingredient_name)   -> [{ingredient_name, category, food_group}]
    get_substitute_recipes(recipe_id, ingredient_name)
                                                  -> [{id, name, similarity}]   (유사도 높은 순)
    get_substitute_recipe(recipe_id)              -> {id, name, ingredients, steps, similarity}
"""
from __future__ import annotations

import json
from pathlib import Path

_DATA_PATH = Path(__file__).parent / "data" / "recipes_demo.json"
_DB = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
_RECIPES: dict = _DB["recipes"]
_DEMOS: dict = {o["id"]: o for o in _DB["demos"]}

# 데모용 재료 분류 (임시값). 실제로는 모델/재료 DB에서 온다.
_FOOD_GROUP = {
    "dairy": "Dairy and Egg Products", "fat": "Fats and Oils", "sweet": "Sweets",
    "grain": "Cereal Grains and Pasta", "baked": "Baked Products",
    "veg": "Vegetables and Vegetable Products", "fruit": "Fruits and Fruit Juices",
    "legume": "Legumes and Legume Products", "spice": "Spices and Herbs",
    "sauce": "Soups, Sauces, and Gravies", "poultry": "Poultry Products",
    "pork": "Pork Products", "fish": "Finfish and Shellfish Products",
    "sausage": "Sausages and Luncheon Meats",
}
_INGREDIENT_INFO_TABLE = """
alfredo sauce|sauce|sauce;almond extract|flavoring|spice;apple|fruit|fruit;applesauce|fruit puree|fruit;
bacon|meat|pork;banana|fruit|fruit;bananas|fruit|fruit;beef broth|broth|sauce;bell pepper|vegetable|veg;
bisquick baking mix|flour|baked;black beans|beans|legume;brown sugar|sweetener|sweet;buttermilk|milk|dairy;
butternut squash|vegetable|veg;cabbage|leafy vegetable|veg;canola oil|oil|fat;capers|pickled|veg;
cauliflower|vegetable|veg;cheddar cheese|cheese|dairy;chicken|meat|poultry;chicken broth|broth|sauce;
chickpeas|beans|legume;chocolate chips|mix-in|sweet;cinnamon|spice|spice;corn|vegetable|veg;
cottage cheese|cheese|dairy;cranberries|berry|fruit;cucumber|vegetable|veg;egg noodles|pasta|grain;
elbow macaroni|pasta|grain;fettuccine|pasta|grain;fish sauce|sauce|sauce;garam masala|spice|spice;
ginger|spice|spice;greek yogurt|yogurt|dairy;ground chicken|ground meat|poultry;ground cumin|spice|spice;
ground turkey|ground meat|poultry;ham|meat|pork;hard-boiled eggs|egg|dairy;heavy cream|cream|dairy;
honey|sweetener|sweet;honey mustard|condiment|spice;italian sausage|sausage|sausage;leek|allium|veg;
lemon zest|flavoring|fruit;maple syrup|sweetener|sweet;margarine|fat|fat;marinara sauce|tomato sauce|sauce;
milk|milk|dairy;miracle whip|dressing|fat;monterey jack cheese|cheese|dairy;mozzarella cheese|cheese|dairy;
mushrooms|mushroom|veg;noodles|pasta|grain;nutmeg|spice|spice;olives|pickled|fruit;oyster sauce|sauce|sauce;
peas|vegetable|veg;penne pasta|pasta|grain;pinto beans|beans|legume;plain yogurt|yogurt|dairy;
pumpkin|vegetable|veg;quinoa|grain|grain;raspberries|berry|fruit;red bell pepper|vegetable|veg;
red onion|allium|veg;ricotta cheese|cheese|dairy;rolled oats|grain|grain;romano cheese|cheese|dairy;
sesame oil|oil|fat;shallots|allium|veg;shrimp|seafood|fish;sour cream|cream|dairy;spinach|leafy vegetable|veg;
sweet pickle relish|condiment|veg;teriyaki sauce|sauce|sauce;tofu|protein|legume;tomato sauce|tomato sauce|sauce;
tuna|seafood|fish;turkey|meat|poultry;turmeric|spice|spice;vegetable oil|oil|fat;
whole wheat flour|flour|grain;yellow mustard|condiment|spice
"""
_INGREDIENT_INFO = {
    name: (category, _FOOD_GROUP[group])
    for name, category, group in (
        row.strip().split("|") for row in _INGREDIENT_INFO_TABLE.split(";") if row.strip()
    )
}

# 대체 레시피 상세 요청은 id만 받으므로, 데모에서는 마지막 목록 조회의 유사도를 기억해 둔다.
_last_similarity: dict[str, float] = {}


def list_recipes() -> list[dict]:
    """원본 레시피 목록."""
    return [{"id": rid, "name": _RECIPES[rid]["name"]} for rid in _DEMOS]


def get_recipe(recipe_id: str) -> dict:
    """원본 레시피 상세."""
    r = _RECIPES[recipe_id]  # 없으면 KeyError → 404
    return {"id": recipe_id, "name": r["name"], "ingredients": r["ingredients"], "steps": r["steps"]}


def get_substitutes(recipe_id: str, ingredient_name: str) -> list[dict]:
    """뺄 재료를 골랐을 때 대체 재료 후보."""
    demo = _DEMOS.get(recipe_id)
    cands = demo["substitutes"].get(ingredient_name, []) if demo else []
    out = []
    for c in cands:
        category, food_group = _INGREDIENT_INFO.get(c["name"], (None, None))
        out.append({"ingredient_name": c["name"], "category": category, "food_group": food_group})
    return out


def get_substitute_recipes(recipe_id: str, ingredient_name: str) -> list[dict]:
    """대체 재료(ingredient_name)를 골랐을 때 유사 레시피 목록, 유사도 높은 순."""
    demo = _DEMOS.get(recipe_id)
    best: dict[str, float] = {}
    if demo:
        # 요청에 뺄 재료가 없으므로, 데모에서는 이 대체 재료가 나온 모든 후보의 결과를 합친다.
        for cands in demo["substitutes"].values():
            for c in cands:
                if c["name"] != ingredient_name:
                    continue
                for r in c["results"]:
                    best[r["id"]] = max(best.get(r["id"], 0.0), min(r["score"], 1.0))
    _last_similarity.update(best)
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    return [{"id": rid, "name": _RECIPES[rid]["name"], "similarity": round(sim, 3)} for rid, sim in ranked]


def get_substitute_recipe(recipe_id: str) -> dict:
    """대체 레시피 상세."""
    r = _RECIPES[recipe_id]
    return {
        "id": recipe_id, "name": r["name"], "ingredients": r["ingredients"], "steps": r["steps"],
        "similarity": _last_similarity.get(recipe_id),
    }
