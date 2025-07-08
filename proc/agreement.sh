#!/bin/bash

rm -f $2
./bin/duckdb $2 <<SQL
PRAGMA enable_progress_bar;
INSTALL 'json';
LOAD 'json';

CREATE TEMP TABLE results AS SELECT * FROM read_ndjson_auto('$1');

CREATE TABLE ability AS (
    SELECT *
    FROM results
    WHERE quantity = 'ability'
);

CREATE TABLE next_item AS (
    SELECT *
    FROM results
    WHERE quantity = 'next_item'
);

CREATE TABLE item_scores AS (
    SELECT *
    FROM results
    WHERE quantity = 'item_scores'
);

CREATE TABLE item_rankings AS (
    SELECT *
    FROM results
    WHERE quantity = 'item_rankings'
);

CREATE TABLE likelihood AS (
    SELECT *
    FROM results
    WHERE quantity = 'likelihood'
);
SQL
