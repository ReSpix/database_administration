"""Типовые составы блюд исследовательского и демонстрационного меню.

Названия ингредиентов приведены к английским ключам графа. Составы
описывают по одному варианту рецепта без количеств.
"""

from collections import Counter
from collections.abc import Iterable
import math


_RECIPES = {
    "Пицца": "flour tomato mozzarella_cheese basil olive_oil",
    "Паста": "pasta tomato garlic parmesan_cheese olive_oil",
    "Ризотто": "arborio_rice chicken_broth parmesan_cheese onion butter white_wine",
    "Лазанья": "lasagna_noodle ground_beef tomato ricotta_cheese mozzarella_cheese",
    "Тирамису": "mascarpone ladyfinger coffee egg cocoa sugar",
    "Бургер": "ground_beef hamburger_bun cheddar_cheese lettuce tomato pickle",
    "Картофель фри": "potato vegetable_oil salt",
    "Хот-дог": "hot_dog hot_dog_bun mustard ketchup",
    "Стейк": "beef butter garlic black_pepper",
    "Крылышки": "chicken_wing hot_sauce butter garlic",
    "Суши": "rice salmon rice_vinegar wasabi",
    "Роллы": "rice nori salmon cucumber rice_vinegar",
    "Рамен": "ramen_noodle pork egg soy_sauce scallion",
    "Тэрияки": "chicken soy_sauce mirin ginger sugar",
    "Мисо-суп": "miso tofu wakame_seaweed scallion dashi",
    "Лапша": "noodle soy_sauce sesame_oil carrot cabbage",
    "Димсамы": "flour shrimp pork ginger scallion",
    "Утка по-пекински": "duck hoisin_sauce cucumber scallion flour",
    "Рис с овощами": "rice carrot pea egg soy_sauce",
    "Хачапури": "flour cheese egg butter yeast",
    "Хинкали": "flour ground_beef pork onion cilantro black_pepper",
    "Шашлык": "pork onion black_pepper vinegar",
    "Лобио": "kidney_bean onion cilantro walnut garlic",
    "Борщ": "beet cabbage potato carrot beef sour_cream",
    "Пельмени": "flour ground_beef pork onion egg",
    "Блины": "flour milk egg butter sugar",
    "Салат Оливье": "potato carrot pea egg pickle mayonnaise chicken",
    "Шаурма": "pita_bread chicken cucumber tomato garlic yogurt",
    "Хумус": "chickpea tahini lemon garlic olive_oil",
    "Фалафель": "chickpea parsley cilantro cumin garlic",
    "Кебаб": "lamb onion cumin paprika parsley",
    "Тако": "corn_tortilla ground_beef onion cilantro lime",
    "Буррито": "flour_tortilla rice black_bean ground_beef salsa",
    "Кесадилья": "flour_tortilla cheddar_cheese chicken bell_pepper onion",
    "Начос": "tortilla_chip cheddar_cheese jalapeno salsa sour_cream",
    "Салат": "lettuce cucumber tomato olive_oil lemon",
    "Смузи": "banana strawberry yogurt",
    "Гречка": "buckwheat_groat butter salt",
    "Куриная грудка": "chicken_breast lemon garlic olive_oil",
    "Чизкейк": "cream_cheese egg sugar graham_cracker butter",
    "Мороженое": "cream milk sugar vanilla",
    "Панна-котта": "cream gelatin sugar vanilla",
    "Эклер": "flour butter egg milk chocolate sugar",
    "Margherita": "flour tomato mozzarella_cheese basil olive_oil",
    "Pepperoni": "flour tomato mozzarella_cheese pepperoni",
    "Vegetarian": "flour tomato mozzarella_cheese bell_pepper mushroom olive",
    "Four Cheese": "flour mozzarella_cheese parmesan_cheese gorgonzola provolone_cheese",
    "Ribeye Steak": "rib_eye_steak butter garlic black_pepper",
    "Filet Mignon": "beef_tenderloin butter thyme black_pepper",
    "Burger": "ground_beef hamburger_bun cheddar_cheese lettuce tomato pickle",
    "Salmon Roll": "rice nori salmon cucumber rice_vinegar",
    "Tuna Sashimi": "tuna soy_sauce wasabi",
    "California Roll": "rice nori crab avocado cucumber rice_vinegar",
    "Eel Roll": "rice nori eel cucumber soy_sauce mirin",
}

DISH_INGREDIENTS = {dish: tuple(recipe.split()) for dish, recipe in _RECIPES.items()}
_DISH_NAMES = {dish.casefold(): dish for dish in DISH_INGREDIENTS}


def dish_ingredients(dish: str) -> tuple[str, ...]:
    """Вернуть состав по названию. Для нового блюда требуется запись в справочнике."""
    name = _DISH_NAMES.get(dish.strip().casefold())
    if name is None:
        raise KeyError(f"В справочнике нет состава для блюда {dish!r}")
    return DISH_INGREDIENTS[name]


def ingredient_profile(orders: Iterable[str | tuple[str, float]]) -> dict[str, float]:
    """Распределить вес каждого заказа поровну между его ингредиентами."""
    totals: Counter[str] = Counter()
    for order in orders:
        dish, count = (order, 1) if isinstance(order, str) else order
        if not math.isfinite(count) or count < 0:
            raise ValueError(f"Недопустимый вес блюда {dish!r}: {count}")
        if count:
            ingredients = dish_ingredients(dish)
            for ingredient in ingredients:
                totals[ingredient] += count / len(ingredients)
    total = sum(totals.values())
    return {ingredient: weight / total for ingredient, weight in totals.items()}


def ingredients_for_menu(dish: str) -> tuple[str, ...]:
    """Return the catalog composition, if available."""
    return DISH_INGREDIENTS.get(_DISH_NAMES.get(dish.strip().casefold(), ""), ())
