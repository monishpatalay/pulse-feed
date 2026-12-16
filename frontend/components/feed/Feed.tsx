"use client";

import { Guide } from "./Guide";
import { Phone } from "./Phone";
import { Screen } from "./Screen";
import { SignalPanel } from "./SignalPanel";
import { useFeed } from "./useFeed";

export function Feed() {
  const feed = useFeed();
  return (
    <div className="mx-auto grid h-[calc(100dvh-var(--header-h))] w-full max-w-[1440px] grid-cols-1 items-center overflow-hidden lg:grid-cols-[1fr_auto_1fr] lg:gap-10 lg:px-10 xl:gap-16">
      <div className="hidden lg:block">
        <Guide pressed={feed.pressed} />
      </div>
      <Phone>
        <Screen feed={feed} />
      </Phone>
      <div className="hidden lg:block">
        <SignalPanel feed={feed} />
      </div>
    </div>
  );
}
