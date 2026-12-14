*** Settings ***
Documentation     End-to-end checkout flow on https://www.saucedemo.com/ (headless Chromium).
Library           Browser
Test Setup        Open Saucedemo
Test Teardown     Close Browser


*** Variables ***
${URL}                      https://www.saucedemo.com/
${VALID_USER}               standard_user
${VALID_PASSWORD}           secret_sauce
${ITEM_NAME}                Sauce Labs Backpack
${USERNAME_FIELD}           [data-test="username"]
${PASSWORD_FIELD}           [data-test="password"]
${LOGIN_BUTTON}             [data-test="login-button"]
${PRODUCTS_TITLE}           [data-test="title"]
${ADD_TO_CART_BUTTON}       [data-test="add-to-cart-sauce-labs-backpack"]
${REMOVE_BUTTON}            [data-test="remove-sauce-labs-backpack"]
${CART_BADGE}               [data-test="shopping-cart-badge"]
${CART_LINK}                [data-test="shopping-cart-link"]
${CART_ITEM_NAME}           [data-test="inventory-item-name"]
${CHECKOUT_BUTTON}          [data-test="checkout"]
${FIRST_NAME_FIELD}         [data-test="firstName"]
${LAST_NAME_FIELD}          [data-test="lastName"]
${POSTAL_CODE_FIELD}        [data-test="postalCode"]
${CONTINUE_BUTTON}          [data-test="continue"]
${FINISH_BUTTON}            [data-test="finish"]
${COMPLETE_HEADER}          [data-test="complete-header"]


*** Test Cases ***
Valid User Can Login Add Item To Cart And Checkout
    [Documentation]    Logs in with a valid user, adds one item, and completes checkout.
    [Tags]    web    smoke    saucedemo
    Login With Valid User
    Assert Login Was Successful
    Add Item To Cart
    Assert Item Was Added To Cart
    Checkout Order
    Assert Checkout Was Successful


*** Keywords ***
Open Saucedemo
    New Browser    chromium    headless=True
    New Context    viewport={'width': 1280, 'height': 720}
    New Page    ${URL}

Login With Valid User
    Fill Text      ${USERNAME_FIELD}    ${VALID_USER}
    Fill Text      ${PASSWORD_FIELD}    ${VALID_PASSWORD}
    Click          ${LOGIN_BUTTON}

Assert Login Was Successful
    Wait For Elements State    ${PRODUCTS_TITLE}    visible
    Get Text    ${PRODUCTS_TITLE}    ==    Products

Add Item To Cart
    Click    ${ADD_TO_CART_BUTTON}

Assert Item Was Added To Cart
    Get Element Count    ${REMOVE_BUTTON}    ==    1
    Get Text    ${CART_BADGE}    ==    1

Checkout Order
    Click    ${CART_LINK}
    Wait For Elements State    ${CHECKOUT_BUTTON}    visible
    Get Text    ${CART_ITEM_NAME}    ==    ${ITEM_NAME}
    Click    ${CHECKOUT_BUTTON}
    Fill Text    ${FIRST_NAME_FIELD}    Test
    Fill Text    ${LAST_NAME_FIELD}    User
    Fill Text    ${POSTAL_CODE_FIELD}    12345
    Click    ${CONTINUE_BUTTON}
    Wait For Elements State    ${FINISH_BUTTON}    visible
    Click    ${FINISH_BUTTON}

Assert Checkout Was Successful
    Wait For Elements State    ${COMPLETE_HEADER}    visible
    Get Text    ${COMPLETE_HEADER}    ==    Thank you for your order!
