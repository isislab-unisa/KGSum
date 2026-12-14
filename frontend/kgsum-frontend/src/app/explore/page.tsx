"use client"
import {ReactNode} from "react";

export default function QueryBuilder(): ReactNode {

    return (
        <iframe
            src="http://cloud.isislab.it:12280/kgsum-graphdb"
            className="grow"
        />
    );
}
